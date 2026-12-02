/*
 Copyright (c) 2026 Xiamen Yaji Software Co., Ltd.

 https://www.cocos.com/

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights to
 use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 of the Software, and to permit persons to whom the Software is furnished to do so,
 subject to the following conditions:

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE SOFTWARE.
*/

import { DEBUG } from 'internal:constants';
import { LoadOp, StoreOp } from '../../gfx';
import type { Viewport } from '../../gfx';
import type { ComputePass, ComputeView, CopyPass, MovePass, RasterPass, RasterView, RenderGraph, ResolvePass, ResourceGraph } from './render-graph';
import { RenderGraphValue } from './render-graph';
import { AccessType, AttachmentType, ResolveFlags, ResourceFlags, ResourceResidency } from './types';

const INVALID_ID = 0xFFFFFFFF;
const COMPUTE_READ_FLAGS = ResourceFlags.SAMPLED | ResourceFlags.STORAGE | ResourceFlags.UNIFORM;

export const enum WebGPUPassMergeFlag {
    NONE = 0,
    NEED_BEGIN = 1 << 0,
    NEED_END = 1 << 1,
    BOTH = (1 << 0) | (1 << 1),
}

function setSubtreeValid (rg: RenderGraph, vertID: number, valid: boolean): void {
    rg.setValid(vertID, valid);
    if (rg.numChildren(vertID)) {
        for (const e of rg.children(vertID)) {
            setSubtreeValid(rg, rg.child(e), valid);
        }
    }
}

function viewportEquals (a: Readonly<Viewport>, b: Readonly<Viewport>): boolean {
    return a.left === b.left && a.top === b.top
        && a.width === b.width && a.height === b.height
        && a.minDepth === b.minDepth && a.maxDepth === b.maxDepth;
}

function hasPassHazard (a: RasterPass, b: RasterPass): boolean {
    for (const [name, av] of a.rasterViews) {
        if (av.accessType !== AccessType.READ && b.computeViews.has(name)) return true;
    }
    for (const [name, bv] of b.rasterViews) {
        if (bv.accessType !== AccessType.READ && a.computeViews.has(name)) return true;
    }
    for (const [name, aViews] of a.computeViews) {
        const bViews = b.computeViews.get(name);
        if (!bViews) continue;
        if (aViews.some((v): boolean => v.accessType !== AccessType.READ)
            || bViews.some((v): boolean => v.accessType !== AccessType.READ)) {
            return true;
        }
    }
    return false;
}

function hasSubpassResolves (pass: RasterPass): boolean {
    const sg = pass.subpassGraph;
    for (let s = 0, n = sg.nv(); s < n; ++s) {
        if (sg.getSubpass(s).resolvePairs.length) return true;
    }
    return false;
}

function canMergeRasterPasses (prev: RasterPass, curr: RasterPass): boolean {
    if (prev.count !== curr.count || prev.quality !== curr.quality
        || !prev.rasterViews.size || prev.rasterViews.size !== curr.rasterViews.size
        || !viewportEquals(prev.viewport, curr.viewport)
        || hasSubpassResolves(prev) || hasSubpassResolves(curr)) {
        return false;
    }
    const it = prev.rasterViews.entries();
    for (const [name, cv] of curr.rasterViews) {
        const [pn, pv] = it.next().value as [string, RasterView];
        if (pn !== name || cv.attachmentType !== pv.attachmentType || cv.accessType !== pv.accessType
            || cv.loadOp !== LoadOp.LOAD || pv.storeOp !== StoreOp.STORE || cv.storeOp !== StoreOp.STORE) {
            return false;
        }
    }
    return true;
}

/**
 * Recording-order linear compiler plan (zero steady-state GC):
 * backward value-edge dead-pass culling, DEBUG hazard check, LOAD pass merge & [firstUse, lastUse] intervals.
 */
export class WebGPUGraphCompilerPlan {
    public topPassCount = 0;
    public alivePassCount = 0;
    public culledPassCount = 0;
    public topPassVerts = new Uint32Array(32);
    public alivePasses = new Uint8Array(32);
    public mergeFlags = new Uint8Array(32);
    public resFirstUse = new Int32Array(64);
    public resLastUse = new Int32Array(64);
    public resUsedFlags = new Uint16Array(64);
    private _needed = new Uint8Array(64);

    public compile (rg: RenderGraph, resGraph: ResourceGraph): void {
        const vertCount = rg.nv();
        const resCount = resGraph.nv();
        if (vertCount > this.topPassVerts.length) {
            const cap = vertCount * 2;
            this.topPassVerts = new Uint32Array(cap);
            this.alivePasses = new Uint8Array(cap);
            this.mergeFlags = new Uint8Array(cap);
        }
        if (resCount > this.resFirstUse.length) {
            const cap = resCount * 2;
            this.resFirstUse = new Int32Array(cap);
            this.resLastUse = new Int32Array(cap);
            this.resUsedFlags = new Uint16Array(cap);
            this._needed = new Uint8Array(cap);
        }

        let topCount = 0;
        for (let v = 0; v < vertCount; ++v) {
            if (rg.getParent(v) === INVALID_ID) this.topPassVerts[topCount++] = v;
        }
        this.topPassCount = topCount;

        this._needed.fill(0, 0, resCount);
        let aliveCount = 0;
        for (let i = topCount - 1; i >= 0; --i) {
            const alive = this._evalBackward(rg, resGraph, this.topPassVerts[i]);
            this.alivePasses[i] = alive ? 1 : 0;
            if (alive) ++aliveCount;
        }
        this.alivePassCount = aliveCount;
        this.culledPassCount = topCount - aliveCount;

        this.resFirstUse.fill(-1, 0, resCount);
        this.resLastUse.fill(-1, 0, resCount);
        this.resUsedFlags.fill(0, 0, resCount);

        let groupStart = -1;
        let prevIdx = -1;
        let prevRaster: RasterPass | null = null;
        let step = -1;
        for (let i = 0; i < topCount; ++i) {
            const vertID = this.topPassVerts[i];
            const alive = this.alivePasses[i] === 1;
            setSubtreeValid(rg, vertID, alive);
            if (!alive) {
                this.mergeFlags[i] = WebGPUPassMergeFlag.NONE;
                continue;
            }
            const kind = rg.w(vertID);
            if (kind === RenderGraphValue.RasterPass) {
                const curr = rg.value(RenderGraphValue.RasterPass, vertID);
                let canMerge = prevRaster !== null && canMergeRasterPasses(prevRaster, curr);
                for (let g = groupStart; canMerge && g < i; ++g) {
                    if (this.alivePasses[g] && hasPassHazard(rg.value(RenderGraphValue.RasterPass, this.topPassVerts[g]), curr)) {
                        canMerge = false;
                    }
                }
                if (canMerge) {
                    this.mergeFlags[prevIdx] &= ~WebGPUPassMergeFlag.NEED_END;
                    this.mergeFlags[i] = WebGPUPassMergeFlag.NEED_END;
                } else {
                    this.mergeFlags[i] = WebGPUPassMergeFlag.BOTH;
                    groupStart = i;
                    ++step;
                }
                prevIdx = i;
                prevRaster = curr;
            } else {
                this.mergeFlags[i] = WebGPUPassMergeFlag.NONE;
                groupStart = -1;
                prevIdx = -1;
                prevRaster = null;
                ++step;
            }
            this._recordLifetimes(resGraph, kind, rg.object(vertID), step);
        }
    }

    private _isNeeded (resGraph: ResourceGraph, name: string): boolean {
        const id = resGraph.find(name);
        if (id === INVALID_ID || this._needed[id]) return true;
        const r = resGraph.getTraits(id).residency;
        return r !== ResourceResidency.MANAGED && r !== ResourceResidency.MEMORYLESS;
    }

    private _setNeeded (resGraph: ResourceGraph, name: string, val: number): void {
        const id = resGraph.find(name);
        if (id !== INVALID_ID) this._needed[id] = val;
    }

    private _hasNeededWrite (resGraph: ResourceGraph, viewsMap: Map<string, ComputeView[]>): boolean {
        for (const [name, views] of viewsMap) {
            for (const v of views) {
                if (v.accessType !== AccessType.READ) {
                    if (this._isNeeded(resGraph, name)) return true;
                    break;
                }
            }
        }
        return false;
    }

    private _markReads (resGraph: ResourceGraph, viewsMap: Map<string, ComputeView[]>): void {
        for (const [name, views] of viewsMap) {
            for (const v of views) {
                if (v.accessType !== AccessType.WRITE) {
                    this._setNeeded(resGraph, name, 1);
                    break;
                }
            }
        }
    }

    private _evalBackward (rg: RenderGraph, resGraph: ResourceGraph, vertID: number): boolean {
        const kind = rg.w(vertID);
        if (kind === RenderGraphValue.RasterPass) {
            const pass = rg.value(RenderGraphValue.RasterPass, vertID);
            const sg = pass.subpassGraph;
            const subCount = sg.nv();
            let alive = this._hasNeededWrite(resGraph, pass.computeViews);
            for (const [name, v] of pass.rasterViews) {
                if (alive) break;
                if (v.accessType !== AccessType.READ && this._isNeeded(resGraph, name)) alive = true;
            }
            for (let s = 0; s < subCount && !alive; ++s) {
                for (const rp of sg.getSubpass(s).resolvePairs) {
                    if (this._isNeeded(resGraph, rp.target)) { alive = true; break; }
                }
            }
            if (!alive) return false;
            if (DEBUG) {
                for (const [name, rv] of pass.rasterViews) {
                    if (rv.accessType !== AccessType.READ && pass.computeViews.has(name)) {
                        throw new Error(`WebGPU read-write hazard in "${rg.getName(vertID)}": "${name}".`);
                    }
                }
            }
            for (let s = subCount - 1; s >= 0; --s) {
                const pairs = sg.getSubpass(s).resolvePairs;
                for (let r = pairs.length - 1; r >= 0; --r) {
                    this._setNeeded(resGraph, pairs[r].target, 0);
                    this._setNeeded(resGraph, pairs[r].source, 1);
                }
            }
            for (const [name, v] of pass.rasterViews) {
                this._setNeeded(resGraph, name, (v.accessType === AccessType.READ || v.loadOp === LoadOp.LOAD) ? 1 : 0);
            }
            this._markReads(resGraph, pass.computeViews);
            return true;
        }
        if (kind === RenderGraphValue.Compute) {
            const pass = rg.value(RenderGraphValue.Compute, vertID);
            if (pass.computeViews.size && !this._hasNeededWrite(resGraph, pass.computeViews)) return false;
            this._markReads(resGraph, pass.computeViews);
            return true;
        }
        if (kind === RenderGraphValue.Copy) {
            const pass = rg.value(RenderGraphValue.Copy, vertID);
            let alive = false;
            for (const p of pass.copyPairs) if (this._isNeeded(resGraph, p.target)) { alive = true; break; }
            for (const p of pass.uploadPairs) if (alive || this._isNeeded(resGraph, p.target)) { alive = true; break; }
            if (!alive) return false;
            for (let i = pass.copyPairs.length - 1; i >= 0; --i) {
                const p = pass.copyPairs[i];
                if (p.mipLevels === INVALID_ID && p.numSlices === INVALID_ID) this._setNeeded(resGraph, p.target, 0);
                this._setNeeded(resGraph, p.source, 1);
            }
            for (let i = pass.uploadPairs.length - 1; i >= 0; --i) {
                const p = pass.uploadPairs[i];
                if (p.mipLevels === INVALID_ID && p.numSlices === INVALID_ID) this._setNeeded(resGraph, p.target, 0);
            }
            return true;
        }
        if (kind === RenderGraphValue.Resolve) {
            const pass = rg.value(RenderGraphValue.Resolve, vertID);
            let alive = false;
            for (const p of pass.resolvePairs) {
                if (this._isNeeded(resGraph, p.target)) { alive = true; break; }
            }
            if (!alive) return false;
            for (let i = pass.resolvePairs.length - 1; i >= 0; --i) {
                const p = pass.resolvePairs[i];
                this._setNeeded(resGraph, p.target, 0);
                this._setNeeded(resGraph, p.source, 1);
            }
            return true;
        }
        if (kind === RenderGraphValue.Move) {
            const pass = rg.value(RenderGraphValue.Move, vertID);
            let alive = false;
            for (const p of pass.movePairs) {
                if (this._isNeeded(resGraph, p.target)) { alive = true; break; }
            }
            if (!alive) return false;
            for (let i = pass.movePairs.length - 1; i >= 0; --i) {
                const p = pass.movePairs[i];
                this._setNeeded(resGraph, p.target, 0);
                this._setNeeded(resGraph, p.source, 1);
            }
            return true;
        }
        return false;
    }

    private _recordLifetimes (resGraph: ResourceGraph, type: RenderGraphValue, obj: unknown, step: number): void {
        if (type === RenderGraphValue.RasterPass) {
            const pass = obj as RasterPass;
            for (const [name, rv] of pass.rasterViews) {
                const flag = rv.attachmentType === AttachmentType.DEPTH_STENCIL
                    ? ResourceFlags.DEPTH_STENCIL_ATTACHMENT
                    : (rv.attachmentType === AttachmentType.SHADING_RATE ? ResourceFlags.SHADING_RATE : ResourceFlags.COLOR_ATTACHMENT);
                this._touch(resGraph, name, step, flag);
            }
            const sg = pass.subpassGraph;
            for (let s = 0, n = sg.nv(); s < n; ++s) {
                for (const rp of sg.getSubpass(s).resolvePairs) {
                    const flag = (rp.resolveFlags & (ResolveFlags.DEPTH | ResolveFlags.STENCIL))
                        ? ResourceFlags.DEPTH_STENCIL_ATTACHMENT
                        : ResourceFlags.COLOR_ATTACHMENT;
                    this._touch(resGraph, rp.source, step, flag);
                    this._touch(resGraph, rp.target, step, flag);
                }
            }
            this._touchComputeViews(resGraph, pass.computeViews, step);
        } else if (type === RenderGraphValue.Compute) {
            this._touchComputeViews(resGraph, (obj as ComputePass).computeViews, step);
        } else if (type === RenderGraphValue.Copy) {
            const pass = obj as CopyPass;
            for (const p of pass.uploadPairs) this._touch(resGraph, p.target, step, ResourceFlags.TRANSFER_DST);
            for (const p of pass.copyPairs) {
                this._touch(resGraph, p.source, step, ResourceFlags.TRANSFER_SRC);
                this._touch(resGraph, p.target, step, ResourceFlags.TRANSFER_DST);
            }
        } else if (type === RenderGraphValue.Resolve) {
            const pass = obj as ResolvePass;
            for (const rp of pass.resolvePairs) {
                const flag = (rp.resolveFlags & (ResolveFlags.DEPTH | ResolveFlags.STENCIL))
                    ? ResourceFlags.DEPTH_STENCIL_ATTACHMENT
                    : ResourceFlags.COLOR_ATTACHMENT;
                this._touch(resGraph, rp.source, step, flag | ResourceFlags.TRANSFER_SRC);
                this._touch(resGraph, rp.target, step, flag | ResourceFlags.TRANSFER_DST);
            }
        } else if (type === RenderGraphValue.Move) {
            const pass = obj as MovePass;
            for (const mp of pass.movePairs) {
                this._touch(resGraph, mp.source, step, ResourceFlags.TRANSFER_SRC);
                this._touch(resGraph, mp.target, step, ResourceFlags.TRANSFER_DST);
            }
        }
    }

    private _touchComputeViews (resGraph: ResourceGraph, viewsMap: Map<string, ComputeView[]>, step: number): void {
        for (const [name, views] of viewsMap) {
            let flags = ResourceFlags.NONE;
            for (const v of views) flags |= v.accessType === AccessType.READ ? COMPUTE_READ_FLAGS : ResourceFlags.STORAGE;
            this._touch(resGraph, name, step, flags);
        }
    }

    private _touch (resGraph: ResourceGraph, name: string, step: number, flags: ResourceFlags): void {
        const id = resGraph.find(name);
        if (id === INVALID_ID) return;
        if (this.resFirstUse[id] === -1) this.resFirstUse[id] = step;
        this.resLastUse[id] = step;
        this.resUsedFlags[id] |= flags;
    }
}
