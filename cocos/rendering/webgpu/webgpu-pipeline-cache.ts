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
import { warn } from '../../core/platform/debug';

export interface IWebGPUPipelineHost {
    readonly device: GPUDevice;
    uidOf (obj: object): number;
}

export interface WebGPURenderTargetSignature {
    readonly colorFormats: readonly GPUTextureFormat[];
    readonly depthStencilFormat: GPUTextureFormat | null;
    readonly sampleCount: number;
    readonly depthReadOnly?: boolean;
    readonly stencilReadOnly?: boolean;
}

export interface WebGPUShaderAttribute {
    readonly name: string;
    readonly location: number;
    readonly format: GPUVertexFormat;
    readonly byteSize: number;
}

export interface WebGPUGraphicsProgramDesc {
    readonly vertexModule: GPUShaderModule;
    readonly vertexEntryPoint?: string;
    readonly fragmentModule?: GPUShaderModule | null;
    readonly fragmentEntryPoint?: string;
    readonly attributes: readonly WebGPUShaderAttribute[];
}

export interface WebGPUComputeProgramDesc {
    readonly computeModule: GPUShaderModule;
    readonly computeEntryPoint?: string;
}

export interface WebGPUVertexStreamLayout {
    readonly arrayStride: number;
    readonly stepMode: GPUVertexStepMode;
    readonly attributes: readonly { readonly name: string; readonly offset: number; readonly format: GPUVertexFormat }[];
}

export interface WebGPUBlendTargetDesc {
    readonly blend: boolean;
    readonly writeMask: GPUColorWriteFlags;
    readonly srcColor?: GPUBlendFactor;
    readonly dstColor?: GPUBlendFactor;
    readonly colorOp?: GPUBlendOperation;
    readonly srcAlpha?: GPUBlendFactor;
    readonly dstAlpha?: GPUBlendFactor;
    readonly alphaOp?: GPUBlendOperation;
}

export interface WebGPURenderStateDesc {
    readonly topology: GPUPrimitiveTopology;
    readonly stripIndexFormat?: GPUIndexFormat;
    readonly frontFace: GPUFrontFace;
    readonly cullMode: GPUCullMode;
    readonly depthTest: boolean;
    readonly depthWrite: boolean;
    readonly depthCompare: GPUCompareFunction;
    readonly depthBias: number;
    readonly depthBiasSlopeScale: number;
    readonly depthBiasClamp: number;
    readonly stencilTestFront: boolean;
    readonly stencilFront?: GPUStencilFaceState;
    readonly stencilTestBack: boolean;
    readonly stencilBack?: GPUStencilFaceState;
    readonly stencilReadMask: number;
    readonly stencilWriteMask: number;
    readonly stencilRef: number;
    readonly blendTargets: readonly WebGPUBlendTargetDesc[];
    readonly alphaToCoverageEnabled?: boolean;
}

export interface WebGPURenderPipelineEntry {
    readonly pipeline: GPURenderPipeline;
    readonly stencilRef: number;
    readonly hasDepthStencil: boolean;
    readonly topology: GPUPrimitiveTopology;
    readonly defaultVertexSlot: number;
}

export interface WebGPUComputePipelineEntry {
    readonly pipeline: GPUComputePipeline;
}

const DEFAULT_BLEND: WebGPUBlendTargetDesc = { blend: false, writeMask: 0xF };

function defaultAttrFormat (shaderFormat: GPUVertexFormat): GPUVertexFormat {
    return shaderFormat.startsWith('uint') ? 'uint32'
        : shaderFormat.startsWith('sint') ? 'sint32' : 'float32';
}

interface PipelineEntry<T> {
    readonly value: T;
    readonly sig: Int32Array;
    readonly boundUIDs: readonly number[];
    lastSerial: number;
}

type PipelineBuckets<T> = Map<number, PipelineEntry<T>[]>;

function evictPipelines<T> (cache: PipelineBuckets<T>, pred: (entry: PipelineEntry<T>) => boolean): number {
    let count = 0;
    for (const [hash, bucket] of cache) {
        for (let i = bucket.length - 1; i >= 0; --i) {
            if (pred(bucket[i])) { bucket.splice(i, 1); ++count; }
        }
        if (!bucket.length) cache.delete(hash);
    }
    return count;
}

function hasStencilAspect (fmt: GPUTextureFormat): boolean {
    return fmt === 'stencil8' || fmt === 'depth24plus-stencil8' || fmt === 'depth32float-stencil8';
}

function toStencilFace (face: GPUStencilFaceState | undefined, readOnly: boolean): GPUStencilFaceState {
    const compare = face?.compare ?? 'always';
    return readOnly
        ? { compare, failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' }
        : { compare, failOp: face?.failOp ?? 'keep', depthFailOp: face?.depthFailOp ?? 'keep', passOp: face?.passOp ?? 'keep' };
}

function toBlendComp (op: GPUBlendOperation = 'add', src: GPUBlendFactor = 'one', dst: GPUBlendFactor = 'zero'): GPUBlendComponent {
    const minMax = op === 'min' || op === 'max';
    return { operation: op, srcFactor: minMax ? 'one' : src, dstFactor: minMax ? 'one' : dst };
}

export class WebGPUPipelineCache {
    private readonly _render: PipelineBuckets<WebGPURenderPipelineEntry> = new Map();
    private readonly _compute: PipelineBuckets<WebGPUComputePipelineEntry> = new Map();
    private readonly _stringIDs = new Map<string, number>();
    private readonly _f32 = new Float32Array(1);
    private readonly _i32 = new Int32Array(this._f32.buffer);
    private readonly _attrSlots: number[] = [];
    private readonly _attrOffsets: number[] = [];
    private readonly _attrFormats: GPUVertexFormat[] = [];
    private readonly _slotCounts: number[] = [];
    private readonly _warnedMissingAttrs = new Set<string>();
    private _defaultVertexSlot = -1;
    private _sig = new Int32Array(64);
    private _sigLen = 0;
    private _serial = 0;

    constructor (private readonly _host: IWebGPUPipelineHost) {}

    public beginFrame (serial: number): void {
        this._serial = serial;
    }

    public getOrCreateRenderPipeline (
        layout: GPUPipelineLayout | 'auto',
        program: WebGPUGraphicsProgramDesc,
        state: WebGPURenderStateDesc,
        vertexStreams: readonly WebGPUVertexStreamLayout[],
        targets: WebGPURenderTargetSignature,
    ): WebGPURenderPipelineEntry {
        const { topology } = state;
        const { depthStencilFormat: dsFmt, sampleCount, colorFormats } = targets;
        const { vertexModule, vertexEntryPoint, fragmentModule, fragmentEntryPoint, attributes } = program;
        const layoutUID = layout === 'auto' ? -1 : this._host.uidOf(layout);
        const vertexUID = this._host.uidOf(vertexModule);
        const fragmentUID = fragmentModule ? this._host.uidOf(fragmentModule) : -1;
        const stripIndexFormat = topology === 'line-strip' || topology === 'triangle-strip' ? state.stripIndexFormat : undefined;
        const isTriangle = topology === 'triangle-list' || topology === 'triangle-strip';
        const alphaToCoverageEnabled = state.alphaToCoverageEnabled === true && sampleCount > 1 && Boolean(fragmentModule) && colorFormats.length > 0;
        const slotCount = this._resolveVertexStreams(vertexUID, attributes, vertexStreams);
        const defaultVertexSlot = this._defaultVertexSlot;

        const hasDepth = dsFmt !== null && dsFmt !== 'stencil8';
        const hasStencil = dsFmt !== null && hasStencilAspect(dsFmt);
        const stencilRO = targets.stencilReadOnly === true;
        const useFront = hasStencil && state.stencilTestFront;
        const useBack = hasStencil && state.stencilTestBack;
        const activeStencil = useFront || useBack;
        const depthWriteEnabled = hasDepth && state.depthWrite && !targets.depthReadOnly;
        const depthCompare: GPUCompareFunction = hasDepth && state.depthTest ? state.depthCompare : 'always';
        const depthBias = hasDepth && isTriangle ? (state.depthBias | 0) : 0;
        const depthBiasSlopeScale = hasDepth && isTriangle ? state.depthBiasSlopeScale : 0;
        const depthBiasClamp = hasDepth && isTriangle ? state.depthBiasClamp : 0;
        const stencilReadMask = activeStencil ? (state.stencilReadMask & 0xFF) : 0;
        const stencilWriteMask = activeStencil && !stencilRO ? (state.stencilWriteMask & 0xFF) : 0;
        const stencilRef = activeStencil ? (state.stencilRef & 0xFF) : 0;

        this._sigLen = 0;
        this._word(layoutUID);
        this._word(vertexUID);
        this._str(vertexEntryPoint);
        this._word(fragmentUID);
        this._str(fragmentModule ? fragmentEntryPoint : undefined);
        this._str(dsFmt);
        this._word(sampleCount);
        this._word(+alphaToCoverageEnabled);
        this._str(topology);
        this._str(stripIndexFormat);
        this._str(state.frontFace);
        this._str(state.cullMode);
        if (dsFmt !== null) {
            this._word(+depthWriteEnabled);
            this._str(depthCompare);
            this._word(depthBias);
            this._float(depthBiasSlopeScale);
            this._float(depthBiasClamp);
            this._word(stencilReadMask);
            this._word(stencilWriteMask);
            this._stencilSig(useFront, state.stencilFront, stencilRO);
            this._stencilSig(useBack, state.stencilBack, stencilRO);
        }
        if (fragmentModule) {
            this._word(colorFormats.length);
            for (let i = 0; i < colorFormats.length; ++i) {
                const t = state.blendTargets[i] ?? state.blendTargets[0] ?? DEFAULT_BLEND;
                this._str(colorFormats[i]);
                this._word(t.writeMask & 0xF);
                this._word(+t.blend);
                if (t.blend) {
                    this._blendSig(t.colorOp, t.srcColor, t.dstColor);
                    this._blendSig(t.alphaOp, t.srcAlpha, t.dstAlpha);
                }
            }
        }
        this._word(slotCount);
        for (let s = 0; s < slotCount; ++s) {
            const count = this._slotCounts[s];
            this._word(count);
            if (!count) continue;
            const isDefault = s === defaultVertexSlot;
            this._word(isDefault ? 0 : vertexStreams[s].arrayStride);
            this._str(isDefault ? 'vertex' : vertexStreams[s].stepMode);
            for (let i = 0; i < attributes.length; ++i) {
                if (this._attrSlots[i] === s) {
                    this._word(attributes[i].location);
                    this._word(this._attrOffsets[i]);
                    this._str(this._attrFormats[i]);
                }
            }
        }

        const hash = this._hash();
        const cached = this._find(this._render, hash);
        if (cached) return cached.stencilRef === stencilRef ? cached : { ...cached, stencilRef };

        const buffers: ({ arrayStride: number; stepMode: GPUVertexStepMode; attributes: GPUVertexAttribute[] } | null)[] =
            new Array(slotCount).fill(null);
        for (let i = 0; i < attributes.length; ++i) {
            const s = this._attrSlots[i];
            if (s < 0) continue;
            const isDefault = s === defaultVertexSlot;
            const buf = buffers[s] ?? (buffers[s] = {
                arrayStride: isDefault ? 0 : vertexStreams[s].arrayStride,
                stepMode: isDefault ? 'vertex' : vertexStreams[s].stepMode,
                attributes: [],
            });
            buf.attributes.push({ shaderLocation: attributes[i].location, offset: this._attrOffsets[i], format: this._attrFormats[i] });
        }

        const primitive: GPUPrimitiveState = { topology, frontFace: state.frontFace, cullMode: state.cullMode };
        if (stripIndexFormat !== undefined) primitive.stripIndexFormat = stripIndexFormat;
        const descriptor: GPURenderPipelineDescriptor = {
            layout,
            vertex: { module: vertexModule, entryPoint: vertexEntryPoint, buffers },
            primitive,
            multisample: { count: sampleCount, alphaToCoverageEnabled },
        };
        if (fragmentModule) {
            descriptor.fragment = {
                module: fragmentModule,
                entryPoint: fragmentEntryPoint,
                targets: colorFormats.map((format, i): GPUColorTargetState => {
                    const t = state.blendTargets[i] ?? state.blendTargets[0] ?? DEFAULT_BLEND;
                    return t.blend
                        ? { format, writeMask: t.writeMask & 0xF, blend: { color: toBlendComp(t.colorOp, t.srcColor, t.dstColor), alpha: toBlendComp(t.alphaOp, t.srcAlpha, t.dstAlpha) } }
                        : { format, writeMask: t.writeMask & 0xF };
                }),
            };
        }
        if (dsFmt !== null) {
            descriptor.depthStencil = {
                format: dsFmt,
                depthWriteEnabled,
                depthCompare,
                depthBias,
                depthBiasSlopeScale,
                depthBiasClamp,
                stencilFront: useFront ? toStencilFace(state.stencilFront, stencilRO) : undefined,
                stencilBack: useBack ? toStencilFace(state.stencilBack, stencilRO) : undefined,
                stencilReadMask,
                stencilWriteMask,
            };
        }
        const pipeline = this._host.device.createRenderPipeline(descriptor);
        const entry: WebGPURenderPipelineEntry = { pipeline, stencilRef, hasDepthStencil: dsFmt !== null, topology, defaultVertexSlot };
        const boundUIDs = layout === 'auto' ? [vertexUID] : [layoutUID, vertexUID];
        if (fragmentModule) boundUIDs.push(fragmentUID);
        this._store(this._render, hash, entry, boundUIDs);
        return entry;
    }

    public getOrCreateComputePipeline (layout: GPUPipelineLayout | 'auto', program: WebGPUComputeProgramDesc): WebGPUComputePipelineEntry {
        const layoutUID = layout === 'auto' ? -1 : this._host.uidOf(layout);
        const moduleUID = this._host.uidOf(program.computeModule);
        this._sigLen = 0;
        this._word(layoutUID);
        this._word(moduleUID);
        this._str(program.computeEntryPoint);

        const hash = this._hash();
        const cached = this._find(this._compute, hash);
        if (cached) return cached;

        const pipeline = this._host.device.createComputePipeline({
            layout,
            compute: { module: program.computeModule, entryPoint: program.computeEntryPoint },
        });
        const entry: WebGPUComputePipelineEntry = { pipeline };
        this._store(this._compute, hash, entry, layout === 'auto' ? [moduleUID] : [layoutUID, moduleUID]);
        return entry;
    }

    public onObjectEvict (uid: number): void {
        const pred = (entry: PipelineEntry<unknown>): boolean => entry.boundUIDs.includes(uid);
        evictPipelines(this._render, pred);
        evictPipelines(this._compute, pred);
    }

    public sweepIdle (maxIdleFrames: number): number {
        const serial = this._serial;
        const pred = (entry: PipelineEntry<unknown>): boolean => serial - entry.lastSerial > maxIdleFrames;
        return evictPipelines(this._render, pred) + evictPipelines(this._compute, pred);
    }

    public release (): void {
        this._render.clear();
        this._compute.clear();
        this._stringIDs.clear();
        this._warnedMissingAttrs.clear();
        this._serial = 0;
    }

    private _word (value: number): void {
        if (this._sigLen === this._sig.length) {
            const sig = new Int32Array(this._sigLen * 2);
            sig.set(this._sig);
            this._sig = sig;
        }
        this._sig[this._sigLen++] = value;
    }

    private _float (value: number): void {
        this._f32[0] = value;
        this._word(this._i32[0]);
    }

    private _str (value: string | null | undefined): void {
        if (value == null) { this._word(0); return; }
        let id = this._stringIDs.get(value);
        if (id === undefined) this._stringIDs.set(value, id = this._stringIDs.size + 1);
        this._word(id);
    }

    private _stencilSig (enabled: boolean, face: GPUStencilFaceState | undefined, readOnly: boolean): void {
        this._word(+enabled);
        if (!enabled) return;
        this._str(face?.compare ?? 'always');
        this._str(readOnly ? 'keep' : (face?.failOp ?? 'keep'));
        this._str(readOnly ? 'keep' : (face?.depthFailOp ?? 'keep'));
        this._str(readOnly ? 'keep' : (face?.passOp ?? 'keep'));
    }

    private _blendSig (op: GPUBlendOperation = 'add', src: GPUBlendFactor = 'one', dst: GPUBlendFactor = 'zero'): void {
        const minMax = op === 'min' || op === 'max';
        this._str(op);
        this._str(minMax ? 'one' : src);
        this._str(minMax ? 'one' : dst);
    }

    private _resolveVertexStreams (
        vertexUID: number,
        attributes: readonly WebGPUShaderAttribute[],
        streams: readonly WebGPUVertexStreamLayout[],
    ): number {
        const counts = this._slotCounts;
        for (let i = 0; i <= streams.length; ++i) counts[i] = 0;
        let slotCount = 0;
        let defaultVertexSlot = -1;
        const maxVertexBuffers = this._host.device.limits?.maxVertexBuffers ?? 8;
        for (let i = 0; i < attributes.length; ++i) {
            const { name, format } = attributes[i];
            let slot = -1;
            let offset = 0;
            let resolvedFormat = format;
            for (let j = 0; j < streams.length && slot < 0; ++j) {
                const stream = streams[j];
                for (let k = 0; k < stream.attributes.length; ++k) {
                    const attr = stream.attributes[k];
                    if (attr.name === name) {
                        slot = j; offset = attr.offset; resolvedFormat = attr.format;
                        break;
                    }
                }
            }
            if (slot < 0 && (name === 'a_vertexId' || name === 'a_instanceId')) {
                this._attrSlots[i] = -1;
                continue;
            }
            if (slot < 0) {
                const dummySlot = streams.length;
                if (dummySlot >= maxVertexBuffers) {
                    throw new Error(`No free WebGPU vertex buffer slot for missing shader attribute: ${name}`);
                }
                slot = dummySlot;
                offset = 0;
                resolvedFormat = defaultAttrFormat(format);
                defaultVertexSlot = dummySlot;
                if (DEBUG) {
                    const available = streams.map((s) => s.attributes.map((a) => a.name).join(',')).join('|');
                    const warnKey = `${vertexUID}:${name}:${available}`;
                    if (!this._warnedMissingAttrs.has(warnKey)) {
                        this._warnedMissingAttrs.add(warnKey);
                        warn(`WebGPU shader attribute "${name}" (${format}) is missing from vertex streams [${available}]; binding default ${resolvedFormat} slot ${dummySlot}.`);
                    }
                }
            }
            ++counts[slot];
            if (slot + 1 > slotCount) slotCount = slot + 1;
            this._attrSlots[i] = slot;
            this._attrOffsets[i] = offset;
            this._attrFormats[i] = resolvedFormat;
        }
        this._defaultVertexSlot = defaultVertexSlot;
        return slotCount;
    }

    private _hash (): number {
        let h = 0x811c9dc5;
        for (let i = 0; i < this._sigLen; ++i) h = Math.imul(h ^ this._sig[i], 0x01000193);
        return h >>> 0;
    }

    private _find<T> (cache: PipelineBuckets<T>, hash: number): T | undefined {
        const bucket = cache.get(hash);
        if (!bucket) return undefined;
        const len = this._sigLen;
        const sig = this._sig;
        outer: for (let i = 0; i < bucket.length; ++i) {
            const entry = bucket[i];
            if (entry.sig.length !== len) continue;
            for (let k = 0; k < len; ++k) if (entry.sig[k] !== sig[k]) continue outer;
            entry.lastSerial = this._serial;
            return entry.value;
        }
        return undefined;
    }

    private _store<T> (cache: PipelineBuckets<T>, hash: number, value: T, boundUIDs: readonly number[]): void {
        const entry: PipelineEntry<T> = { value, sig: this._sig.slice(0, this._sigLen), boundUIDs, lastSerial: this._serial };
        const bucket = cache.get(hash);
        if (bucket) bucket.push(entry);
        else cache.set(hash, [entry]);
    }
}
