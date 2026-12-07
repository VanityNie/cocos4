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
import { ClearFlagBit, deviceManager, Format, LoadOp, StoreOp } from '../../gfx';
import type { Color, Device, Texture, Viewport } from '../../gfx';
import { enableWebGPUSmallUBOBatching, flushWebGPUSmallUBOPool } from '../../gfx/webgpu/webgpu-buffer';
import type { Camera } from '../../render-scene/scene/camera';
import { WebGPUCommandRecorder } from '../webgpu/webgpu-command-recorder';
import type { WebGPUParticleBatcher } from '../webgpu/webgpu-command-recorder';
import { gfxFormatToGPUTextureFormat } from '../webgpu/webgpu-format-utils';
import { WebGPUPassBindingTable } from '../webgpu/webgpu-pass-binding-table';
import type { WebGPUBufferSlice, WebGPUPassBindResult } from '../webgpu/webgpu-pass-binding-table';
import { WebGPUPipelineCache } from '../webgpu/webgpu-pipeline-cache';
import type { WebGPURenderTargetSignature } from '../webgpu/webgpu-pipeline-cache';
import { WebGPUResourceTable } from '../webgpu/webgpu-resource-table';
import type { WebGPUColorAttachmentDesc, WebGPUDepthStencilAttachmentDesc, WebGPUTextureDesc, WebGPUTextureViewOptions } from '../webgpu/webgpu-resource-table';
import { WebGPUSceneBridge } from '../webgpu/webgpu-scene-bridge';
import type { LayoutGraphData } from './layout-graph';
import type {
    Blit, ComputePass, ComputeView, CopyPass, MovePass, RasterPass, RasterView, RenderData, RenderGraph, ResolvePass, ResourceDesc, ResourceGraph, SceneData,
} from './render-graph';
import { BlitType, RenderGraphValue, ResourceGraphValue } from './render-graph';
import { AccessType, AttachmentType, CopyPair, ResolveFlags, ResourceDimension, ResourceFlags, ResourceResidency, SceneFlags, UpdateFrequency } from './types';
import type { RenderQueue } from './web-pipeline-types';

const INVALID_ID = 0xFFFFFFFF;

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
        let id = resGraph.find(name);
        if (id === INVALID_ID) return true;
        for (; id !== INVALID_ID; id = resGraph.getParent(id)) {
            if (this._needed[id] || !isTransient(resGraph.getTraits(id).residency)) return true;
        }
        return false;
    }

    private _setNeeded (resGraph: ResourceGraph, name: string, val: number): void {
        const id = resGraph.find(name);
        if (id === INVALID_ID) return;
        this._needed[id] = val;
        if (val) {
            for (let parent = resGraph.getParent(id); parent !== INVALID_ID; parent = resGraph.getParent(parent)) this._needed[parent] = val;
        }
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
                const id = resGraph.find(name);
                const desc = id === INVALID_ID ? null : resGraph.getDesc(id);
                const partial = desc && isPartialViewport(pass.viewport, desc.width, desc.height);
                this._setNeeded(resGraph, name, (v.accessType !== AccessType.WRITE || v.loadOp === LoadOp.LOAD || partial) ? 1 : 0);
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
            for (const p of pass.uploadPairs) {
                this._touch(resGraph, p.target, step, ResourceFlags.TRANSFER_DST);
                const id = resGraph.find(p.target);
                if (id !== INVALID_ID) this.resFirstUse[id] = 0;
            }
            for (const p of pass.copyPairs) {
                this._touch(resGraph, p.source, step, ResourceFlags.TRANSFER_SRC);
                this._touch(resGraph, p.target, step, ResourceFlags.TRANSFER_DST);
            }
        } else if (type === RenderGraphValue.Resolve) {
            const pass = obj as ResolvePass;
            for (const rp of pass.resolvePairs) {
                if (rp.resolveFlags === ResolveFlags.NONE) continue;
                const flag = (rp.resolveFlags & (ResolveFlags.DEPTH | ResolveFlags.STENCIL))
                    ? ResourceFlags.DEPTH_STENCIL_ATTACHMENT
                    : ResourceFlags.COLOR_ATTACHMENT;
                const src = resGraph.find(rp.source);
                const multisampled = src !== INVALID_ID && resGraph.getDesc(src).sampleCount > 1;
                this._touch(resGraph, rp.source, step, multisampled ? flag : ResourceFlags.TRANSFER_SRC);
                this._touch(resGraph, rp.target, step, multisampled ? flag : ResourceFlags.TRANSFER_DST);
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
            const id = resGraph.find(name);
            if (id === INVALID_ID) continue;
            const desc = resGraph.getDesc(id);
            const readFlag = desc.flags & ResourceFlags.STORAGE ? ResourceFlags.STORAGE
                : desc.dimension === ResourceDimension.BUFFER ? ResourceFlags.UNIFORM : ResourceFlags.SAMPLED;
            let flags = ResourceFlags.NONE;
            for (const v of views) flags |= v.accessType === AccessType.READ ? readFlag : ResourceFlags.STORAGE;
            this._touch(resGraph, name, step, flags);
        }
    }

    private _touch (resGraph: ResourceGraph, name: string, step: number, flags: ResourceFlags): void {
        for (let id = resGraph.find(name); id !== INVALID_ID; id = resGraph.getParent(id)) {
            if (this.resFirstUse[id] === -1) this.resFirstUse[id] = step;
            this.resLastUse[id] = step;
            this.resUsedFlags[id] |= flags;
        }
    }
}

const TEXTURE_COPY_SRC = 0x01;
const TEXTURE_COPY_DST = 0x02;
const TEXTURE_BINDING = 0x04;
const TEXTURE_STORAGE = 0x08;
const TEXTURE_ATTACHMENT = 0x10;
const BUFFER_COPY_SRC = 0x04;
const BUFFER_COPY_DST = 0x08;
const BUFFER_UNIFORM = 0x40;
const BUFFER_STORAGE = 0x80;
const BUFFER_INDIRECT = 0x100;
const ATTACHMENT_FLAGS = ResourceFlags.COLOR_ATTACHMENT | ResourceFlags.DEPTH_STENCIL_ATTACHMENT;

function isTransient (residency: ResourceResidency): boolean {
    return residency === ResourceResidency.MANAGED || residency === ResourceResidency.MEMORYLESS;
}

function isPartialViewport (vp: Readonly<Viewport>, width: number, height: number): boolean {
    return vp.width > 0 && vp.height > 0 && (vp.left !== 0 || vp.top !== 0 || vp.width < width || vp.height < height);
}

function textureUsage (flags: ResourceFlags): GPUTextureUsageFlags {
    return (flags & ResourceFlags.TRANSFER_SRC ? TEXTURE_COPY_SRC : 0)
        | (flags & ResourceFlags.TRANSFER_DST ? TEXTURE_COPY_DST : 0)
        | (flags & (ResourceFlags.SAMPLED | ResourceFlags.INPUT_ATTACHMENT) ? TEXTURE_BINDING : 0)
        | (flags & ResourceFlags.STORAGE ? TEXTURE_STORAGE : 0)
        | (flags & ATTACHMENT_FLAGS ? TEXTURE_ATTACHMENT : 0);
}

function bufferUsage (flags: ResourceFlags): GPUBufferUsageFlags {
    return (flags & ResourceFlags.TRANSFER_SRC ? BUFFER_COPY_SRC : 0)
        | (flags & ResourceFlags.TRANSFER_DST ? BUFFER_COPY_DST : 0)
        | (flags & ResourceFlags.UNIFORM ? BUFFER_UNIFORM : 0)
        | (flags & ResourceFlags.STORAGE ? BUFFER_STORAGE : 0)
        | (flags & ResourceFlags.INDIRECT ? BUFFER_INDIRECT : 0);
}

export interface WebGPUExecutorInit {
    resourceGraph: ResourceGraph;
    layoutGraph: LayoutGraphData;
    bridge?: WebGPUSceneBridge;
    gfxDevice?: Device | null;
    width?: number;
    height?: number;
    globalRenderData?: RenderData | null;
    particleBatcher?: WebGPUParticleBatcher | null;
    beforePrepare?: ((rg: RenderGraph) => void) | null;
    resolveRenderQueue?: ((sceneVertID: number, sceneData: SceneData) => RenderQueue | null) | null;
    profilerProvider?: (() => { subModels: readonly any[]; enabled: boolean } | null) | null;
}

interface PreparedBindings {
    readonly pass: WebGPUPassBindResult | null;
    readonly phase: WebGPUPassBindResult | null;
    readonly phaseID: number;
}

export class WebGPUExecutor {
    public readonly plan = new WebGPUGraphCompilerPlan();
    public readonly bridge: WebGPUSceneBridge;
    public readonly resourceTable: WebGPUResourceTable;
    public readonly pipelineCache: WebGPUPipelineCache;
    public readonly passBindingTable: WebGPUPassBindingTable;
    public readonly recorder: WebGPUCommandRecorder;

    private readonly _aliasViews = new Map<string, WebGPUTextureViewOptions>();
    private readonly _bufferSlices = new Map<string, WebGPUBufferSlice>();
    private readonly _transientTextures = new Set<number>();
    private readonly _bindings = new Map<number, PreparedBindings>();
    private readonly _targetSigCache = new Map<string, WebGPURenderTargetSignature>();
    private readonly _gfxDevice: Device | null;
    private _serial = 0;
    private _width: number;
    private _height: number;

    constructor (private readonly _init: WebGPUExecutorInit) {
        const { layoutGraph, resourceGraph } = _init;
        const gfxDevice = this._gfxDevice = _init.gfxDevice ?? (_init.bridge ? null : deviceManager.gfxDevice);
        if (!_init.bridge && !gfxDevice) throw new Error('WebGPUExecutor requires a WebGPU device');
        const bridge = this.bridge = _init.bridge ?? WebGPUSceneBridge.fromGfxDevice(gfxDevice!, layoutGraph, resourceGraph);
        enableWebGPUSmallUBOBatching(bridge.device, true);
        const table = this.resourceTable = new WebGPUResourceTable(bridge);
        bridge.attachResourceTable(table);
        this.pipelineCache = new WebGPUPipelineCache(bridge);
        this.passBindingTable = new WebGPUPassBindingTable({
            device: bridge.device,
            uidOf: bridge.uidOf.bind(bridge),
            getBindGroupLayout: bridge.getBindGroupLayout.bind(bridge),
            resolveStorageImageFormat: bridge.resolveStorageImageFormat.bind(bridge),
            getTextureViewByName: (name, options) => table.getTextureViewByName(name, { ...options, ...this._aliasViews.get(name) }),
            getBufferByName: (name) => this._bufferSlices.get(name) ?? null,
            getSamplerByName: bridge.getSamplerByName.bind(bridge),
            unwrapTextureView: bridge.unwrapTextureView.bind(bridge),
            unwrapBufferSlice: bridge.unwrapBufferSlice.bind(bridge),
            unwrapSampler: bridge.unwrapSampler.bind(bridge),
            getDefaultTextureView: bridge.getDefaultTextureView.bind(bridge),
            getDefaultSampler: bridge.getDefaultSampler.bind(bridge),
            getDefaultStorageBuffer: bridge.getDefaultStorageBuffer.bind(bridge),
        }, layoutGraph);
        this.recorder = new WebGPUCommandRecorder(bridge, this.pipelineCache, _init.particleBatcher);
        table.onViewEvict = table.onBufferEvict = (_resource: GPUTextureView | GPUBuffer, uid: number): void => {
            this.passBindingTable.onResourceEvict(uid);
            bridge.onResourceEvict(uid);
        };
        this._width = _init.width ?? 0;
        this._height = _init.height ?? 0;
    }

    public execute (rg: RenderGraph): void {
        const { plan, bridge, resourceTable, pipelineCache, passBindingTable, recorder } = this;
        plan.compile(rg, this._init.resourceGraph);
        const serial = ++this._serial;
        bridge.beginFrame(serial);
        resourceTable.beginFrame(serial);
        pipelineCache.beginFrame(serial);
        passBindingTable.beginFrame(serial);
        recorder.beginFrame();
        this._syncResources();
        this._init.beforePrepare?.(rg);
        this._prepareFrame(rg);

        const encoder = bridge.device.createCommandEncoder();
        let step = -1;
        let renderEncoder: GPURenderPassEncoder | null = null;
        let width = 0;
        let height = 0;
        for (let i = 0; i < plan.topPassCount; ++i) {
            if (!plan.alivePasses[i]) continue;
            const id = plan.topPassVerts[i];
            const kind = rg.w(id);
            if (kind !== RenderGraphValue.RasterPass || (plan.mergeFlags[i] & WebGPUPassMergeFlag.NEED_BEGIN)) ++step;
            switch (kind) {
            case RenderGraphValue.RasterPass: {
                const pass = rg.value(kind, id);
                if (plan.mergeFlags[i] & WebGPUPassMergeFlag.NEED_BEGIN) {
                    ({ renderEncoder, width, height } = this._beginRasterPass(encoder, pass, rg.getName(id), step));
                }
                this._recordRaster(rg, id, pass.viewport, width, height, pass.showStatistics);
                if (plan.mergeFlags[i] & WebGPUPassMergeFlag.NEED_END) {
                    renderEncoder!.end();
                    recorder.endRenderPass();
                    renderEncoder = null;
                }
                break;
            }
            case RenderGraphValue.Compute: {
                const computeEncoder = encoder.beginComputePass({ label: rg.getName(id) });
                recorder.beginComputePass(computeEncoder);
                this._recordCompute(rg, id);
                computeEncoder.end();
                recorder.endComputePass();
                break;
            }
            case RenderGraphValue.Copy:
                for (const pair of rg.value(kind, id).copyPairs) this._copy(encoder, pair);
                break;
            case RenderGraphValue.Resolve:
                for (const pair of rg.value(kind, id).resolvePairs) {
                    if (pair.resolveFlags !== ResolveFlags.NONE) {
                        recorder.resolveTexture(encoder, resourceTable, this._texture(pair.source), this._texture(pair.target), pair.resolveFlags);
                    }
                }
                break;
            case RenderGraphValue.Move:
                for (const pair of rg.value(kind, id).movePairs) {
                    this._copy(encoder, new CopyPair(pair.source, pair.target, pair.mipLevels, pair.numSlices,
                        0, 0, 0, pair.targetMostDetailedMip, pair.targetFirstSlice, pair.targetPlaneSlice), true);
                }
                break;
            default: break;
            }
        }
        flushWebGPUSmallUBOPool(bridge.device);
        bridge.device.queue.submit([encoder.finish()]);
        const gfxQueue = this._gfxDevice?.queue as {
            numDrawCalls?: number;
            numDispatches?: number;
            numInstances?: number;
            numTris?: number;
        } | undefined;
        if (gfxQueue && typeof gfxQueue.numDrawCalls === 'number') {
            gfxQueue.numDrawCalls += recorder.numDrawCalls;
            gfxQueue.numDispatches = (gfxQueue.numDispatches ?? 0) + recorder.numDispatches;
            gfxQueue.numInstances = (gfxQueue.numInstances ?? 0) + recorder.numInstances;
            gfxQueue.numTris = (gfxQueue.numTris ?? 0) + recorder.numTris;
        }
        resourceTable.endFrameSweep();
        if (pipelineCache.sweepIdle(120) > 0) {
            recorder.invalidatePsoFastCache();
        }
        passBindingTable.endFrameSweep();
        bridge.endFrameSweep();
    }

    public resize (width: number, height: number): void {
        this._width = width;
        this._height = height;
    }

    public invalidateExternalTexture (name: string, texture: GPUTexture | Texture): void {
        const nativeTex = 'createView' in texture ? texture : this.bridge.unwrapTexture(texture);
        if (nativeTex) {
            this.resourceTable.invalidateExternalTexture(name, nativeTex);
        }
    }

    public flushUnused (): void {
        this.resourceTable.flushUnused();
        if (this.pipelineCache.sweepIdle(0) > 0) {
            this.recorder.invalidatePsoFastCache();
        }
        this.passBindingTable.flushUnused();
        this.bridge.endFrameSweep(0);
    }

    public release (): void {
        enableWebGPUSmallUBOBatching(this.bridge.device, false);
        this.recorder.release();
        this.resourceTable.release();
        this.passBindingTable.release();
        this.pipelineCache.release();
        this.bridge.release();
        this._aliasViews.clear();
        this._bufferSlices.clear();
        this._transientTextures.clear();
        this._bindings.clear();
        this._targetSigCache.clear();
    }

    private _syncResources (): void {
        const graph = this._init.resourceGraph;
        const { resFirstUse, resUsedFlags } = this.plan;
        const viewFormats = new Map<number, GPUTextureFormat[]>();
        const resources: number[] = [];
        const aliases: number[] = [];
        this._aliasViews.clear();
        this._bufferSlices.clear();
        this._transientTextures.clear();
        for (let id = 0, count = graph.nv(); id < count; ++id) {
            if (resFirstUse[id] < 0) continue;
            const kind = graph.w(id);
            if (kind !== ResourceGraphValue.FormatView && kind !== ResourceGraphValue.SubresourceView) {
                resources.push(id);
                continue;
            }
            aliases.push(id);
            const view = graph.value(kind, id);
            if (view.format === Format.UNKNOWN) continue;
            const format = this._textureFormat(view.format);
            const root = this._rootResource(id);
            if (view.format === graph.getDesc(root).format) continue;
            let formats = viewFormats.get(root);
            if (!formats) viewFormats.set(root, formats = []);
            if (!formats.includes(format)) formats.push(format);
        }

        resources.sort((a, b) => resFirstUse[a] - resFirstUse[b]);
        for (const id of resources) {
            const name = graph.getName(id);
            const desc = graph.getDesc(id);
            const flags = desc.flags | resUsedFlags[id];
            const persistent = graph.getTraits(id).residency === ResourceResidency.PERSISTENT;
            const kind = graph.w(id);
            switch (kind) {
            case ResourceGraphValue.Swapchain: {
                const rs = graph.value(kind, id);
                if (rs.swapchain) {
                    if (rs.isDepthStencil) this.bridge.importSwapchainDepth(name, rs.swapchain);
                    else this.bridge.importSwapchainColor(name);
                } else {
                    const color = rs.renderWindow?.framebuffer?.colorTextures[0];
                    if (color) this.bridge.importExternalTexture(name, color);
                }
                break;
            }
            case ResourceGraphValue.Framebuffer: {
                const color = graph.value(kind, id).colorTextures[0];
                if (color) this.bridge.importExternalTexture(name, color);
                break;
            }
            case ResourceGraphValue.PersistentTexture:
            case ResourceGraphValue.ManagedTexture: {
                const { texture } = graph.value(kind, id);
                if (texture) this.bridge.importExternalTexture(name, texture);
                else this._acquireTexture(id, name, desc, flags, viewFormats.get(id), persistent || kind === ResourceGraphValue.PersistentTexture);
                break;
            }
            case ResourceGraphValue.PersistentBuffer:
            case ResourceGraphValue.ManagedBuffer: {
                const { buffer } = graph.value(kind, id);
                if (buffer) {
                    const slice = this.bridge.unwrapBufferSlice(buffer);
                    if (!slice) throw new Error(`Cannot import WebGPU buffer "${name}"`);
                    this.resourceTable.importBuffer(name, slice.buffer);
                    this._bufferSlices.set(name, slice);
                } else this._acquireBuffer(id, name, desc, flags, persistent || kind === ResourceGraphValue.PersistentBuffer);
                break;
            }
            case ResourceGraphValue.Managed:
                if (desc.dimension === ResourceDimension.BUFFER) this._acquireBuffer(id, name, desc, flags, persistent);
                else this._acquireTexture(id, name, desc, flags, viewFormats.get(id), persistent);
                break;
            default: break;
            }
        }

        for (const id of aliases) {
            const name = graph.getName(id);
            const parent = graph.getName(graph.getParent(id));
            const inherited = this._aliasViews.get(parent);
            if (graph.w(id) === ResourceGraphValue.SubresourceView) {
                const view = graph.value(ResourceGraphValue.SubresourceView, id);
                this._aliasViews.set(name, {
                    format: view.format === Format.UNKNOWN ? inherited?.format : this._textureFormat(view.format),
                    baseMipLevel: view.indexOrFirstMipLevel,
                    mipLevelCount: view.numMipLevels || undefined,
                    baseArrayLayer: view.firstArraySlice,
                    arrayLayerCount: view.numArraySlices || undefined,
                    plane: view.firstPlane,
                });
            } else {
                const { format } = graph.value(ResourceGraphValue.FormatView, id);
                this._aliasViews.set(name, { ...inherited, format: format === Format.UNKNOWN ? inherited?.format : this._textureFormat(format) });
            }
            this.resourceTable.importTexture(name, this._texture(parent));
        }
    }

    private _rootResource (id: number): number {
        const graph = this._init.resourceGraph;
        for (let parent = graph.getParent(id); parent !== INVALID_ID; parent = graph.getParent(id)) id = parent;
        return id;
    }

    private _textureFormat (format: Format): GPUTextureFormat {
        const result = gfxFormatToGPUTextureFormat(format);
        if (!result) throw new Error(`Unsupported WebGPU texture format ${Format[format]}`);
        return result;
    }

    private _acquireTexture (
        id: number, name: string, desc: ResourceDesc, flags: ResourceFlags, viewFormats: readonly GPUTextureFormat[] | undefined, persistent: boolean,
    ): void {
        const dimension = desc.dimension === ResourceDimension.TEXTURE3D ? '3d' : desc.dimension === ResourceDimension.TEXTURE1D ? '1d' : '2d';
        const texture: WebGPUTextureDesc = {
            width: desc.width || this._width, height: dimension === '1d' ? 1 : desc.height || this._height,
            depthOrArrayLayers: desc.depthOrArraySize || 1, dimension, format: this._textureFormat(desc.format),
            mipLevelCount: desc.mipLevels || 1, sampleCount: desc.sampleCount, usage: textureUsage(flags), viewFormats, label: name,
        };
        if (persistent) this.resourceTable.acquirePersistentTexture(name, texture);
        else {
            this.resourceTable.acquireTransientTexture(name, texture, this.plan.resFirstUse[id], this.plan.resLastUse[id]);
            this._transientTextures.add(id);
        }
    }

    private _acquireBuffer (id: number, name: string, desc: ResourceDesc, flags: ResourceFlags, persistent: boolean): void {
        const bufferDesc = { size: desc.width, usage: bufferUsage(flags), label: name };
        const buffer = persistent ? this.resourceTable.acquirePersistentBuffer(name, bufferDesc)
            : this.resourceTable.acquireTransientBuffer(name, bufferDesc, this.plan.resFirstUse[id], this.plan.resLastUse[id]);
        this._bufferSlices.set(name, { buffer, offset: 0, size: desc.width });
    }

    private _texture (name: string): GPUTexture {
        const texture = this.resourceTable.getTexture(name);
        if (!texture) throw new Error(`Missing WebGPU texture "${name}"`);
        return texture;
    }

    private _prepareFrame (rg: RenderGraph): void {
        this._bindings.clear();
        const { plan, passBindingTable } = this;
        const layout = this._init.layoutGraph;
        for (let i = 0; i < plan.topPassCount; ++i) {
            if (!plan.alivePasses[i]) continue;
            const id = plan.topPassVerts[i];
            const kind = rg.w(id);
            if (kind === RenderGraphValue.Copy) {
                for (const { source, target } of rg.value(kind, id).uploadPairs) {
                    const slice = this._bufferSlices.get(target);
                    if (!slice) throw new Error(`Missing WebGPU upload buffer "${target}"`);
                    this.recorder.uploadBuffer(slice.buffer, source, slice.offset);
                }
            } else if (kind === RenderGraphValue.RasterPass || kind === RenderGraphValue.Compute) {
                this._prepareBindings(rg, id, layout.locateChild(INVALID_ID, rg.getLayout(id)), rg.value(kind, id).computeViews,
                    [this._init.globalRenderData, rg.getData(id)], 2);
            }
        }
        passBindingTable.flushUniforms();
    }

    private _prepareBindings (
        rg: RenderGraph, id: number, layoutID: number, views: ReadonlyMap<string, readonly ComputeView[]>,
        data: readonly (RenderData | null | undefined)[], passDataCount: number,
    ): void {
        const layout = this._init.layoutGraph;
        const queue = rg.w(id) === RenderGraphValue.Queue ? rg.value(RenderGraphValue.Queue, id) : null;
        if (queue && queue.passLayoutID !== INVALID_ID) layoutID = queue.passLayoutID;
        const phaseID = queue && queue.phaseID !== INVALID_ID ? queue.phaseID
            : layoutID === INVALID_ID ? INVALID_ID : layout.locateChild(layoutID, (queue && rg.getLayout(id)) || 'default');
        const owner = `${id}:${rg.getName(id)}`;
        let pass = layoutID === INVALID_ID ? null
            : this.passBindingTable.prepareBindings(layoutID, UpdateFrequency.PER_PASS, owner, data, views, passDataCount);
        if (!pass && phaseID !== INVALID_ID) {
            pass = this.passBindingTable.prepareBindings(phaseID, UpdateFrequency.PER_PASS, owner, data, views, passDataCount);
        }
        const passBinding = pass && { ...pass };
        const phase = phaseID === INVALID_ID ? null
            : this.passBindingTable.prepareBindings(phaseID, UpdateFrequency.PER_PHASE, owner, data, views, passDataCount);
        this._bindings.set(id, { pass: passBinding, phase: phase && { ...phase }, phaseID });

        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const kind = rg.w(child);
            if (kind === RenderGraphValue.Queue) {
                this._prepareBindings(rg, child, layoutID, views, [...data, rg.getData(child)], passDataCount);
            } else if (kind === RenderGraphValue.RasterSubpass) {
                const name = rg.getLayout(child);
                const nested = name ? layout.locateChild(layoutID, name) : layoutID;
                const subLayout = nested === INVALID_ID && name ? layout.locateChild(INVALID_ID, name) : nested;
                const subViews = rg.value(kind, child).computeViews;
                this._prepareBindings(rg, child, subLayout, subViews.size ? new Map([...views, ...subViews]) : views,
                    [...data, rg.getData(child)], passDataCount + 1);
            } else if (kind === RenderGraphValue.Scene || kind === RenderGraphValue.Blit) {
                const childData = rg.getData(child);
                if (childData.constants.size > 0 || childData.buffers.size > 0
                    || childData.textures.size > 0 || childData.samplers.size > 0) {
                    const childOwner = `${child}:${rg.getName(child)}`;
                    const merged = [...data, childData];
                    let childPass = layoutID === INVALID_ID ? null
                        : this.passBindingTable.prepareBindings(layoutID, UpdateFrequency.PER_PASS, childOwner, merged, views, passDataCount);
                    if (!childPass && phaseID !== INVALID_ID) {
                        childPass = this.passBindingTable.prepareBindings(phaseID, UpdateFrequency.PER_PASS, childOwner, merged, views, passDataCount);
                    }
                    const childPassBinding = childPass && { ...childPass };
                    const childPhase = phaseID === INVALID_ID ? null
                        : this.passBindingTable.prepareBindings(phaseID, UpdateFrequency.PER_PHASE, childOwner, merged, views, passDataCount);
                    this._bindings.set(child, { pass: childPassBinding, phase: childPhase && { ...childPhase }, phaseID });
                }
            }
        }
    }

    private _beginRasterPass (encoder: GPUCommandEncoder, pass: RasterPass, label: string, step: number): {
        renderEncoder: GPURenderPassEncoder; width: number; height: number;
    } {
        const graph = this._init.resourceGraph;
        const resolves = new Map<string, string>();
        const subpasses = pass.subpassGraph;
        for (let i = 0, count = subpasses.nv(); i < count; ++i) {
            for (const pair of subpasses.getSubpass(i).resolvePairs) {
                if (pair.resolveFlags !== ResolveFlags.COLOR) throw new Error('WebGPU subpass resolve requires a color attachment');
                resolves.set(pair.source, pair.target);
            }
        }

        const colors: WebGPUColorAttachmentDesc[] = [];
        const clearColors: (Readonly<Color> | null)[] = [];
        let depth: WebGPUDepthStencilAttachmentDesc | undefined;
        let clearFlags = ClearFlagBit.NONE;
        for (const [name, view] of pass.rasterViews) {
            if (view.attachmentType === AttachmentType.SHADING_RATE) continue;
            const texture = this._texture(name);
            const viewOptions = this._aliasViews.get(name);
            const storeOp = view.storeOp === StoreOp.STORE ? 'store' : 'discard';
            const root = this._rootResource(graph.find(name));
            const isTransientLastUse = this._transientTextures.has(root) && this.plan.resLastUse[root] === step;
            const { clearColor, loadOp } = view;
            if (view.attachmentType === AttachmentType.DEPTH_STENCIL) {
                const readOnly = view.accessType === AccessType.READ;
                const flags = !readOnly && loadOp === LoadOp.CLEAR ? view.clearFlags & ClearFlagBit.DEPTH_STENCIL : ClearFlagBit.NONE;
                clearFlags |= flags;
                depth = {
                    texture, viewOptions, depthReadOnly: readOnly, stencilReadOnly: readOnly, isTransientLastUse,
                    depthLoadOp: flags & ClearFlagBit.DEPTH ? 'clear' : 'load', depthStoreOp: storeOp, depthClearValue: clearColor.x,
                    stencilLoadOp: flags & ClearFlagBit.STENCIL ? 'clear' : 'load', stencilStoreOp: storeOp, stencilClearValue: clearColor.y,
                };
            } else {
                const clear = loadOp === LoadOp.CLEAR;
                if (clear) clearFlags |= ClearFlagBit.COLOR;
                clearColors.push(clear ? clearColor : null);
                const target = resolves.get(name);
                colors.push({
                    texture, viewOptions, loadOp: clear ? 'clear' : 'load', storeOp, isTransientLastUse,
                    clearValue: clear ? { r: clearColor.x, g: clearColor.y, b: clearColor.z, a: clearColor.w } : undefined,
                    resolveTarget: target ? this._texture(target) : undefined,
                    resolveViewOptions: target ? this._aliasViews.get(target) : undefined,
                    depthSlice: texture.dimension === '3d' ? 0 : undefined,
                });
            }
        }
        const built = this.resourceTable.buildRenderPassDescriptor(colors, depth, label);
        const width = built.width || pass.width || this._width;
        const height = built.height || pass.height || this._height;
        const { descriptor } = built;
        const rawSig = built.targetSignature;
        const sigKey = `${rawSig.colorFormats.join(',')}|${rawSig.depthStencilFormat ?? ''}|${rawSig.sampleCount}|${rawSig.depthReadOnly ? 1 : 0}|${rawSig.stencilReadOnly ? 1 : 0}`;
        let targetSignature = this._targetSigCache.get(sigKey);
        if (!targetSignature) {
            targetSignature = {
                colorFormats: rawSig.colorFormats.slice(),
                depthStencilFormat: rawSig.depthStencilFormat,
                sampleCount: rawSig.sampleCount,
                depthReadOnly: rawSig.depthReadOnly,
                stencilReadOnly: rawSig.stencilReadOnly,
            };
            this._targetSigCache.set(sigKey, targetSignature);
        }
        const vp = pass.viewport;
        const partialClear = clearFlags && isPartialViewport(vp, width, height);
        if (partialClear) {
            for (const attachment of descriptor.colorAttachments) if (attachment?.loadOp === 'clear') attachment.loadOp = 'load';
            const ds = descriptor.depthStencilAttachment;
            if (ds?.depthLoadOp === 'clear') ds.depthLoadOp = 'load';
            if (ds?.stencilLoadOp === 'clear') ds.stencilLoadOp = 'load';
        }
        const renderEncoder = encoder.beginRenderPass(descriptor);
        this.recorder.beginRenderPass(renderEncoder, targetSignature, width, height);
        if (partialClear) {
            this.recorder.recordPartialClear(clearFlags, clearColors, depth?.depthClearValue ?? 1, depth?.stencilClearValue ?? 0,
                vp.left, vp.top, vp.width, vp.height);
        }
        return { renderEncoder, width, height };
    }

    private _setViewport (vp: Readonly<Viewport>, width: number, height: number): void {
        if (vp.width > 0 && vp.height > 0) this.recorder.setViewportAndScissor(vp.left, vp.top, vp.width, vp.height, vp.minDepth, vp.maxDepth);
        else this.recorder.setViewportAndScissor(0, 0, width, height);
    }

    private _recordRaster (
        rg: RenderGraph, id: number, viewport: Readonly<Viewport>, width: number, height: number, showStatistics: boolean,
    ): void {
        const bindings = this._bindings.get(id)!;
        const recorder = this.recorder;
        this._setViewport(viewport, width, height);
        recorder.setRenderBindGroup(0, bindings.pass);
        recorder.setRenderBindGroup(3, bindings.phase);
        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const kind = rg.w(child);
            switch (kind) {
            case RenderGraphValue.RasterSubpass: {
                const subpass = rg.value(kind, child);
                this._recordRaster(rg, child, subpass.viewport.width > 0 ? subpass.viewport : viewport, width, height,
                    showStatistics || subpass.showStatistics);
                break;
            }
            case RenderGraphValue.Queue:
                this._recordRaster(rg, child, rg.value(kind, child).viewport ?? viewport, width, height, showStatistics);
                break;
            case RenderGraphValue.Viewport:
                viewport = rg.value(kind, child);
                this._setViewport(viewport, width, height);
                continue;
            case RenderGraphValue.Scene: {
                const childBindings = this._bindings.get(child);
                if (childBindings) {
                    recorder.setRenderBindGroup(0, childBindings.pass);
                    recorder.setRenderBindGroup(3, childBindings.phase);
                }
                const scene = rg.value(kind, child);
                const queue = this._init.resolveRenderQueue?.(child, scene);
                if (queue) recorder.recordRenderQueue(queue, scene.flags, this._gfxDevice);
                if (scene.flags & SceneFlags.UI) {
                    const scope = rg.w(id) === RenderGraphValue.Queue ? rg.getParent(id) : id;
                    if (!this._hasUIBlit(rg, scope, scene.camera)) this._recordUI(scene.camera, bindings.phaseID);
                }
                if (childBindings) {
                    recorder.setRenderBindGroup(0, bindings.pass);
                    recorder.setRenderBindGroup(3, bindings.phase);
                }
                continue;
            }
            case RenderGraphValue.Blit: {
                const childBindings = this._bindings.get(child);
                if (childBindings) {
                    recorder.setRenderBindGroup(0, childBindings.pass);
                    recorder.setRenderBindGroup(3, childBindings.phase);
                }
                this._recordBlit(rg.value(kind, child), bindings.phaseID, showStatistics);
                if (childBindings) {
                    recorder.setRenderBindGroup(0, bindings.pass);
                    recorder.setRenderBindGroup(3, bindings.phase);
                }
                continue;
            }
            default: continue;
            }
            this._setViewport(viewport, width, height);
            recorder.setRenderBindGroup(0, bindings.pass);
            recorder.setRenderBindGroup(3, bindings.phase);
        }
    }

    private _hasUIBlit (rg: RenderGraph, id: number, camera: Camera | null): boolean {
        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const kind = rg.w(child);
            if (kind === RenderGraphValue.Blit) {
                const blit = rg.value(kind, child);
                if (blit.blitType === BlitType.DRAW_2D && blit.camera === camera) return true;
            } else if (kind === RenderGraphValue.Queue && this._hasUIBlit(rg, child, camera)) return true;
        }
        return false;
    }

    private _recordUI (camera: Camera | null, phaseID: number): void {
        if (!camera?.scene) return;
        for (const batch of camera.scene.batches) {
            if (!(camera.visibility & batch.visFlags)) continue;
            for (let i = 0; i < batch.shaders.length; ++i) {
                const pass = batch.passes[i];
                if (phaseID === INVALID_ID || phaseID === pass.phaseID) {
                    this.recorder.drawWithPass(pass, batch.shaders[i], batch.inputAssembler, batch.descriptorSet);
                }
            }
        }
    }

    private _recordBlit (blit: Blit, phaseID: number, showStatistics: boolean): void {
        const recorder = this.recorder;
        switch (blit.blitType) {
        case BlitType.FULLSCREEN_QUAD: {
            const pass = blit.material!.passes[blit.passID];
            pass.update();
            recorder.drawFullscreenQuad(pass, pass.getShaderVariant(), null);
            break;
        }
        case BlitType.DRAW_3D:
            for (const model of blit.models) {
                for (const subModel of model.subModels) {
                    for (let i = 0; i < subModel.passes.length; ++i) {
                        recorder.drawWithPass(subModel.passes[i], subModel.shaders[i], subModel.inputAssembler, subModel.descriptorSet);
                    }
                }
            }
            break;
        case BlitType.DRAW_2D:
            this._recordUI(blit.camera, phaseID);
            break;
        case BlitType.DRAW_PROFILE: {
            const profiler = showStatistics ? this._init.profilerProvider?.() : null;
            if (profiler?.enabled) {
                for (const subModel of profiler.subModels) {
                    recorder.drawWithPass(subModel.passes[0], subModel.shaders[0], subModel.inputAssembler, subModel.descriptorSet);
                }
            }
            break;
        }
        default: break;
        }
    }

    private _recordCompute (rg: RenderGraph, id: number): void {
        const bindings = this._bindings.get(id)!;
        const recorder = this.recorder;
        recorder.setComputeBindGroup(0, bindings.pass);
        recorder.setComputeBindGroup(3, bindings.phase);
        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const kind = rg.w(child);
            if (kind === RenderGraphValue.Queue) {
                this._recordCompute(rg, child);
                recorder.setComputeBindGroup(0, bindings.pass);
                recorder.setComputeBindGroup(3, bindings.phase);
            } else if (kind === RenderGraphValue.Dispatch) {
                const dispatch = rg.value(kind, child);
                const pass = dispatch.material!.passes[dispatch.passID];
                pass.update();
                recorder.dispatchCompute(pass, pass.getShaderVariant(), dispatch.threadGroupCountX, dispatch.threadGroupCountY, dispatch.threadGroupCountZ);
            }
        }
    }

    private _copy (encoder: GPUCommandEncoder, pair: Readonly<CopyPair>, move = false): void {
        if (move && pair.source === pair.target) return;
        const src = this._bufferSlices.get(pair.source);
        if (src) {
            const dst = this._bufferSlices.get(pair.target);
            if (!dst) throw new Error(`Missing WebGPU buffer "${pair.target}"`);
            if (!move || src.buffer !== dst.buffer || src.offset !== dst.offset) {
                this.recorder.copyBuffer(encoder, src.buffer, dst.buffer, Math.min(src.size, dst.size), src.offset, dst.offset);
            }
        } else {
            const source = this._texture(pair.source);
            const target = this._texture(pair.target);
            if (!move || source !== target) this.recorder.copyTexture(encoder, source, target, pair);
        }
    }
}
