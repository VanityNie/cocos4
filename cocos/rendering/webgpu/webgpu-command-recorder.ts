import { ClearFlagBit } from '../../gfx';
import type { Color, DescriptorSet, Device, InputAssembler, Shader } from '../../gfx';
import { getDescriptorSetBindingEpoch } from '../../gfx/base/descriptor-set';
import { getWebGPUResourceEpoch } from '../../gfx/webgpu/define';
import type { Pass } from '../../render-scene/core/pass';
import { ResolveFlags, SceneFlags, UpdateFrequency } from '../custom/types';
import type { CopyPair } from '../custom/types';
import type { RenderDrawQueue, RenderInstancingQueue, RenderQueue } from '../custom/web-pipeline-types';
import type { WebGPUPassBindResult } from './webgpu-pass-binding-table';
import type { WebGPUGraphicsProgramDesc, WebGPUPipelineCache, WebGPURenderTargetSignature, WebGPUVertexStreamLayout } from './webgpu-pipeline-cache';
import type { WebGPUResourceTable } from './webgpu-resource-table';
import type { CompiledSlotMeta, WebGPUProgramLayoutInfo, WebGPUSceneBridge } from './webgpu-scene-bridge';

export type WebGPUParticleBatcher = (
    device: Device, instances: RenderDrawQueue['instances'], index: number, end: number,
) => { ia: InputAssembler; last: number } | null;

const INVALID_ID = 0xFFFFFFFF;
const CLEAR_STRIDE = 256;
const CLEAR_SIZE = 144;
const CLEAR_COLOR_COUNT = 8;
const BUF_USAGE_COPY_DST = 0x08;
const BUF_USAGE_INDEX = 0x10;
const BUF_USAGE_VERTEX = 0x20;
const BUF_USAGE_UNIFORM = 0x40;
const STAGE_VERTEX_FRAGMENT = 0x1 | 0x2;
const QUAD_LAYOUT: readonly WebGPUVertexStreamLayout[] = [{
    arrayStride: 16,
    stepMode: 'vertex',
    attributes: [
        { name: 'a_position', offset: 0, format: 'float32x2' },
        { name: 'a_texCoord', offset: 8, format: 'float32x2' },
    ],
}];
const QUAD_VERTICES = new Float32Array([
    -1, -1, 0, 1,
    1, -1, 1, 1,
    -1, 1, 0, 0,
    1, 1, 1, 0,
]);
const QUAD_INDICES = new Uint16Array([0, 1, 2, 1, 3, 2]);
const CLEAR_VERTEX = `
struct ClearValues {
    colors: array<vec4<f32>, 8>,
    depth: vec4<f32>,
}
@group(0) @binding(0) var<uniform> values: ClearValues;

@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(index & 1u) * 4.0 - 1.0;
    let y = f32(index >> 1u) * 4.0 - 1.0;
    return vec4<f32>(x, y, values.depth.x, 1.0);
}`;

interface ClearPipeline {
    readonly targets: WebGPURenderTargetSignature;
    readonly colorMask: number;
    readonly depth: boolean;
    readonly stencil: boolean;
    readonly pipeline: GPURenderPipeline;
}

interface FastPsoRecord {
    shader: Shader;
    passHash: number;
    depthBiasSlop: number;
    depthBiasClamp: number;
    isDepthBias: boolean | number | undefined;
    iaHash: number;
    vbCount: number;
    vb0Stride: number;
    vbStrides: number[] | null;
    indexFormat: GPUIndexFormat | undefined;
    targets: WebGPURenderTargetSignature;
    pipeline: GPURenderPipeline;
    hasDepthStencil: boolean;
    stencilRef: number;
    needsBlendColor: boolean;
    progInfo: WebGPUProgramLayoutInfo;
    backing: { lastSerial: number } | undefined;
}

function sameVBStrides (expected: readonly number[] | null, vbs: readonly { readonly stride: number }[]): boolean {
    if (!expected || expected.length !== vbs.length) return false;
    for (let i = 1; i < vbs.length; ++i) {
        if (expected[i] !== vbs[i].stride) return false;
    }
    return true;
}

type TextureCopyRegion = GPUTexelCopyTextureInfo & { mipLevel: number; origin: { z: number } };

function clamp (value: number, max: number): number {
    return Math.min(Math.max(value, 0), max);
}

function sameFormats (a: readonly GPUTextureFormat[], b: readonly GPUTextureFormat[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; ++i) if (a[i] !== b[i]) return false;
    return true;
}

function mipSize (size: number, mip: number): number {
    return Math.max(1, Math.floor(size / 2 ** mip));
}

interface RenderBundleCacheEntry {
    bundle: GPURenderBundle;
    targets: WebGPURenderTargetSignature;
    bg0: GPUBindGroup;
    bg0DynOffsets: Uint32Array | null;
    bg0DynCount: number;
    bg3: GPUBindGroup;
    bg3DynOffsets: Uint32Array | null;
    bg3DynCount: number;
    resEpoch: number;
    evictEpoch: number;
    psoEpoch: number;
    queueVersion: number;
    dsBindingEpoch: number;
    hasDepthStencil: boolean;
    stencilRef: number;
    count: number;
    numDrawCalls: number;
    numInstances: number;
    numTris: number;
    subModels: unknown[];
    passIndices: Uint8Array;
    shaders: Shader[];
    ias: InputAssembler[];
    iaHashes: Uint32Array;
    passHashes: Uint32Array;
    ds1Versions: Int32Array;
    ds2Versions: Int32Array;
    drawCounts: Uint32Array;
    usedPsoBackings: { lastSerial: number }[];
    usedBgEntries: { lastSerial: number }[];
    lastBgTouchSerial: number;
}

function sameDynOffsets (
    cached: Uint32Array | null, cachedCount: number,
    cur: Uint32Array | null, curStart: number, curCount: number,
): boolean {
    if (cachedCount !== curCount) return false;
    if (cachedCount === 0) return true;
    if (!cached || !cur) return false;
    for (let i = 0; i < cachedCount; ++i) {
        if (cached[i] !== cur[curStart + i]) return false;
    }
    return true;
}

export class WebGPUCommandRecorder {
    public numDrawCalls = 0;
    public numDispatches = 0;
    public numInstances = 0;
    public numTris = 0;

    private _renderEncoder: GPURenderPassEncoder | null = null;
    private _targets: WebGPURenderTargetSignature | null = null;
    private _targetWidth = 0;
    private _targetHeight = 0;
    private _lastRenderPSO: GPURenderPipeline | null = null;
    private _lastBG0: GPUBindGroup | null = null;
    private _lastBG1: GPUBindGroup | null = null;
    private _lastBG2: GPUBindGroup | null = null;
    private _lastBG3: GPUBindGroup | null = null;
    private _curBG0: GPUBindGroup | null = null;
    private _curBG0Result: WebGPUPassBindResult | null = null;
    private _curBG3: GPUBindGroup | null = null;
    private _curBG3Result: WebGPUPassBindResult | null = null;
    private _bundleCache = new WeakMap<RenderQueue, RenderBundleCacheEntry>();
    private _psoEpoch = 0;
    private readonly _lastVBBufs: (GPUBuffer | null)[] = [];
    private readonly _lastVBOffsets: number[] = [];
    private readonly _lastVBSizes: number[] = [];
    private _lastIBBuf: GPUBuffer | null = null;
    private _lastIBOffset = -1;
    private _lastIBSize = -1;
    private _lastIBFormat: GPUIndexFormat | undefined = undefined;
    private _lastStencilRef = -1;
    private _hasBlendColor = false;
    private readonly _blendColor: [number, number, number, number] = [0, 0, 0, 0];

    private _computeEncoder: GPUComputePassEncoder | null = null;
    private _lastComputePSO: GPUComputePipeline | null = null;
    private _lastCompBG0: GPUBindGroup | null = null;
    private _lastCompBG1: GPUBindGroup | null = null;
    private _lastCompBG3: GPUBindGroup | null = null;

    private _dynOffsetsScratch = new Uint32Array(8);
    private readonly _lightOffsets = [0];
    private _quadVB: GPUBuffer | null = null;
    private _quadIB: GPUBuffer | null = null;

    private _clearCursor = 0;
    private _clearRingCapacity = 0;
    private _clearRingBuf: GPUBuffer | null = null;
    private readonly _retiredClearBufs: GPUBuffer[] = [];
    private _clearBGL: GPUBindGroupLayout | null = null;
    private _clearLayout: GPUPipelineLayout | null = null;
    private _clearBG: GPUBindGroup | null = null;
    private readonly _clearValues = new Float32Array(CLEAR_SIZE / Float32Array.BYTES_PER_ELEMENT);
    private readonly _clearOffsets = [0];
    private readonly _clearShaders = new Map<string, GPUShaderModule>();
    private readonly _clearPipelines: ClearPipeline[] = [];
    private _copySource: TextureCopyRegion | null = null;
    private _copyDestination: TextureCopyRegion | null = null;
    private readonly _copyExtent = { width: 0, height: 0, depthOrArrayLayers: 0 };
    private _psoFastCache = new WeakMap<Pass, FastPsoRecord[]>();
    private readonly _sliceScratch: { buffer: GPUBuffer | null; offset: number; size: number } = { buffer: null, offset: 0, size: 0 };

    constructor (
        private readonly _bridge: WebGPUSceneBridge,
        private readonly _pipelineCache: WebGPUPipelineCache,
        private readonly _particleBatcher?: WebGPUParticleBatcher | null,
    ) {}

    public beginFrame (): void {
        this.numDrawCalls = 0;
        this.numDispatches = 0;
        this.numInstances = 0;
        this.numTris = 0;
        this._clearCursor = 0;
        for (let i = 0; i < this._retiredClearBufs.length; ++i) this._retiredClearBufs[i].destroy();
        this._retiredClearBufs.length = 0;
    }

    public invalidatePsoFastCache (): void {
        this._psoFastCache = new WeakMap();
        this._bundleCache = new WeakMap();
        ++this._psoEpoch;
    }

    public release (): void {
        this.endRenderPass();
        this.endComputePass();
        this.beginFrame();
        this._psoFastCache = new WeakMap();
        this._bundleCache = new WeakMap();
        ++this._psoEpoch;
        this._quadVB?.destroy();
        this._quadIB?.destroy();
        this._clearRingBuf?.destroy();
        this._quadVB = this._quadIB = this._clearRingBuf = null;
        this._clearRingCapacity = 0;
        this._clearBGL = this._clearLayout = this._clearBG = null;
        this._clearShaders.clear();
        this._clearPipelines.length = 0;
        this._copySource = this._copyDestination = null;
    }

    public beginRenderPass (encoder: GPURenderPassEncoder, targetSignature: WebGPURenderTargetSignature, targetWidth: number, targetHeight: number): void {
        this.endRenderPass();
        this._renderEncoder = encoder;
        this._targets = targetSignature;
        this._targetWidth = targetWidth;
        this._targetHeight = targetHeight;
    }

    public endRenderPass (): void {
        this._renderEncoder = this._targets = null;
        this._lastRenderPSO = null;
        this._lastBG0 = this._lastBG1 = this._lastBG2 = this._lastBG3 = null;
        this._curBG0 = this._curBG3 = null;
        this._curBG0Result = this._curBG3Result = null;
        this._lastVBBufs.length = 0;
        this._lastVBOffsets.length = 0;
        this._lastVBSizes.length = 0;
        this._lastIBBuf = null;
        this._lastIBOffset = -1;
        this._lastIBSize = -1;
        this._lastIBFormat = undefined;
        this._lastStencilRef = -1;
        this._hasBlendColor = false;
    }

    public setViewportAndScissor (x: number, y: number, width: number, height: number, minDepth = 0, maxDepth = 1): void {
        const enc = this._renderEncoder!;
        const left = clamp(x, this._targetWidth);
        const top = clamp(y, this._targetHeight);
        const right = Math.max(left, clamp(x + width, this._targetWidth));
        const bottom = Math.max(top, clamp(y + height, this._targetHeight));
        const min = clamp(minDepth, 1);
        enc.setViewport(left, top, right - left, bottom - top, min, Math.max(min, clamp(maxDepth, 1)));
        const scissorX = Math.floor(left);
        const scissorY = Math.floor(top);
        enc.setScissorRect(scissorX, scissorY, Math.ceil(right) - scissorX, Math.ceil(bottom) - scissorY);
    }

    public setRenderBindGroup (groupIndex: 0 | 3, result: WebGPUPassBindResult | null): void {
        const group = result?.bindGroup ?? this._bridge.getEmptyBindGroup();
        if (groupIndex === 0) {
            this._curBG0 = group;
            this._curBG0Result = result;
        } else {
            this._curBG3 = group;
            this._curBG3Result = result;
        }
        const previous = groupIndex === 0 ? this._lastBG0 : this._lastBG3;
        if (result?.dynamicOffsetCount) {
            this._renderEncoder!.setBindGroup(groupIndex, group, result.dynamicOffsets, result.dynamicOffsetStart, result.dynamicOffsetCount);
        } else {
            if (previous === group) return;
            this._renderEncoder!.setBindGroup(groupIndex, group);
        }
        const dedupGroup = result?.dynamicOffsetCount ? null : group;
        if (groupIndex === 0) this._lastBG0 = dedupGroup;
        else this._lastBG3 = dedupGroup;
    }

    public drawWithPass (
        pass: Pass, shader: Shader | null, ia: InputAssembler | null, localDS: DescriptorSet | null,
        dynamicOffsets?: readonly number[] | null, instanceCountOverride?: number,
    ): void {
        if (!shader || !ia) return;
        const bridge = this._bridge;
        const ib = ia.indexBuffer;
        const indexFormat: GPUIndexFormat | undefined = ib ? (ib.stride === 4 ? 'uint32' : 'uint16') : undefined;
        const enc = this._renderEncoder!;
        if (!this._bindDrawStateFast(enc, pass, shader, ia, indexFormat, localDS, dynamicOffsets)) return;
        const slice = this._sliceScratch;
        const vbs = ia.vertexBuffers;
        for (let i = 0; i < vbs.length; ++i) {
            if (bridge.unwrapBufferSliceInto(vbs[i], slice)) {
                const buf = slice.buffer!;
                if (this._lastVBBufs[i] !== buf || this._lastVBOffsets[i] !== slice.offset || this._lastVBSizes[i] !== slice.size) {
                    enc.setVertexBuffer(i, buf, slice.offset, slice.size);
                    this._lastVBBufs[i] = buf;
                    this._lastVBOffsets[i] = slice.offset;
                    this._lastVBSizes[i] = slice.size;
                }
            }
        }
        let hasIndex = false;
        if (ib && bridge.unwrapBufferSliceInto(ib, slice)) {
            const buf = slice.buffer!;
            if (this._lastIBBuf !== buf || this._lastIBOffset !== slice.offset || this._lastIBSize !== slice.size || this._lastIBFormat !== indexFormat) {
                enc.setIndexBuffer(buf, indexFormat!, slice.offset, slice.size);
                this._lastIBBuf = buf;
                this._lastIBOffset = slice.offset;
                this._lastIBSize = slice.size;
                this._lastIBFormat = indexFormat;
            }
            hasIndex = true;
        }
        const indirect = ia.indirectBuffer;
        if (indirect && bridge.unwrapBufferSliceInto(indirect, slice)) {
            if (hasIndex) enc.drawIndexedIndirect(slice.buffer!, slice.offset);
            else enc.drawIndirect(slice.buffer!, slice.offset);
            ++this.numDrawCalls;
        } else {
            const di = ia.drawInfo;
            const count = instanceCountOverride ?? (di.instanceCount > 0 ? di.instanceCount : 1);
            if (hasIndex) enc.drawIndexed(di.indexCount, count, di.firstIndex, di.vertexOffset, di.firstInstance);
            else enc.draw(di.vertexCount, count, di.firstVertex, di.firstInstance);
            ++this.numDrawCalls;
            this.numInstances += count;
            const elemCount = hasIndex ? di.indexCount : di.vertexCount;
            this.numTris += Math.floor(elemCount / 3) * Math.max(count, 1);
        }
    }

    public drawFullscreenQuad (pass: Pass, shader: Shader | null, localDS: DescriptorSet | null, dynamicOffsets?: readonly number[] | null): void {
        if (!shader) return;
        const program = this._bridge.extractGraphicsProgram(shader);
        if (!program) return;
        if (!this._quadVB) {
            const device = this._bridge.device;
            const vb = device.createBuffer({ size: QUAD_VERTICES.byteLength, usage: BUF_USAGE_VERTEX | BUF_USAGE_COPY_DST });
            const ib = device.createBuffer({ size: QUAD_INDICES.byteLength, usage: BUF_USAGE_INDEX | BUF_USAGE_COPY_DST });
            this.uploadBuffer(vb, QUAD_VERTICES);
            this.uploadBuffer(ib, QUAD_INDICES);
            this._quadVB = vb;
            this._quadIB = ib;
        }
        const enc = this._renderEncoder!;
        this._bindDrawState(enc, pass, program, QUAD_LAYOUT, 'uint16', localDS, dynamicOffsets);
        enc.setVertexBuffer(0, this._quadVB);
        enc.setIndexBuffer(this._quadIB!, 'uint16');
        this._lastVBBufs[0] = this._quadVB;
        this._lastVBOffsets[0] = 0;
        this._lastVBSizes[0] = QUAD_VERTICES.byteLength;
        this._lastIBBuf = this._quadIB;
        this._lastIBOffset = 0;
        this._lastIBSize = QUAD_INDICES.byteLength;
        this._lastIBFormat = 'uint16';
        enc.drawIndexed(6);
        ++this.numDrawCalls;
        this.numTris += 2;
    }

    public recordRenderQueue (queue: RenderQueue, sceneFlags: SceneFlags, gfxDevice: Device | null): void {
        const probe = (sceneFlags & SceneFlags.REFLECTION_PROBE) !== 0 ? queue.probeQueue : null;
        const offsets = queue.lightByteOffset === INVALID_ID ? null : this._lightOffsets;
        if (offsets) offsets[0] = queue.lightByteOffset;
        try {
            probe?.applyMacro();
            if (sceneFlags & (SceneFlags.OPAQUE | SceneFlags.MASK)) {
                if (!this._tryExecuteOpaqueBundle(queue, sceneFlags, offsets, gfxDevice)) {
                    this._recordDrawQueue(queue.opaqueQueue, offsets, gfxDevice);
                }
                this._recordInstancingQueue(queue.opaqueInstancingQueue, offsets);
            }
            if (sceneFlags & SceneFlags.BLEND) {
                this._recordInstancingQueue(queue.transparentInstancingQueue, offsets);
                this._recordDrawQueue(queue.transparentQueue, offsets, gfxDevice);
            }
        } finally {
            probe?.removeMacro();
        }
    }

    public recordPartialClear (
        clearFlags: ClearFlagBit, clearColors: readonly (Readonly<Color> | null)[] | Readonly<Color> | null,
        clearDepth: number, clearStencil: number, x: number, y: number, width: number, height: number,
    ): void {
        const enc = this._renderEncoder!;
        const targets = this._targets!;
        const format = targets.depthStencilFormat;
        const depth = !!(clearFlags & ClearFlagBit.DEPTH) && format !== null && format !== 'stencil8' && !targets.depthReadOnly;
        const stencil = !!(clearFlags & ClearFlagBit.STENCIL) && (format === 'stencil8' || format === 'depth24plus-stencil8'
            || format === 'depth32float-stencil8') && !targets.stencilReadOnly;
        const colorCount = Math.min(targets.colorFormats.length, CLEAR_COLOR_COUNT);
        const values = this._clearValues;
        values.fill(0);
        let colorMask = 0;
        if (clearFlags & ClearFlagBit.COLOR) {
            const colors = clearColors && !('x' in clearColors) ? clearColors : null;
            const singleColor = clearColors && 'x' in clearColors ? clearColors : null;
            for (let i = 0; i < colorCount; ++i) {
                const color = colors ? colors[i] : singleColor;
                if (colors && !color) continue;
                colorMask |= 1 << i;
                values[i * 4] = color?.x ?? 0;
                values[i * 4 + 1] = color?.y ?? 0;
                values[i * 4 + 2] = color?.z ?? 0;
                values[i * 4 + 3] = color?.w ?? 0;
            }
        }
        if (!colorMask && !depth && !stencil) return;
        values[32] = depth ? clearDepth : 0;
        if (this._clearCursor >= this._clearRingCapacity) this._growClearRing();
        const offset = this._clearCursor++ * CLEAR_STRIDE;
        this.uploadBuffer(this._clearRingBuf!, values, offset);
        enc.setPipeline(this._getClearPipeline(targets, colorMask, depth, stencil));
        this._clearOffsets[0] = offset;
        enc.setBindGroup(0, this._clearBG!, this._clearOffsets);
        if (stencil) this._setStencilRef(enc, clearStencil & 0xFF);
        this.setViewportAndScissor(x, y, width, height, 0, 1);
        enc.draw(3);
        ++this.numDrawCalls;
        this.numTris += 1;
        this._lastRenderPSO = null;
        this._lastBG0 = null;
    }

    public beginComputePass (encoder: GPUComputePassEncoder): void {
        this.endComputePass();
        this._computeEncoder = encoder;
    }

    public endComputePass (): void {
        this._computeEncoder = this._lastComputePSO = null;
        this._lastCompBG0 = this._lastCompBG1 = this._lastCompBG3 = null;
    }

    public setComputeBindGroup (groupIndex: 0 | 3, result: WebGPUPassBindResult | null): void {
        const group = result?.bindGroup ?? this._bridge.getEmptyBindGroup();
        const previous = groupIndex === 0 ? this._lastCompBG0 : this._lastCompBG3;
        if (result?.dynamicOffsetCount) {
            this._computeEncoder!.setBindGroup(groupIndex, group, result.dynamicOffsets, result.dynamicOffsetStart, result.dynamicOffsetCount);
        } else {
            if (previous === group) return;
            this._computeEncoder!.setBindGroup(groupIndex, group);
        }
        const dedupGroup = result?.dynamicOffsetCount ? null : group;
        if (groupIndex === 0) this._lastCompBG0 = dedupGroup;
        else this._lastCompBG3 = dedupGroup;
    }

    public dispatchCompute (pass: Pass, shader: Shader | null, gx: number, gy: number, gz: number, dynamicOffsets?: readonly number[] | null): void {
        if (!shader) return;
        const bridge = this._bridge;
        const program = bridge.extractComputeProgram(shader);
        if (!program) return;
        const enc = this._computeEncoder!;
        const { phaseID, program: name } = pass;
        const { pipeline } = this._pipelineCache.getOrCreateComputePipeline(bridge.getPipelineLayout(phaseID, name), program);
        if (this._lastComputePSO !== pipeline) {
            enc.setPipeline(pipeline);
            this._lastComputePSO = pipeline;
        }
        this._lastCompBG1 = this._bindProgramGroup(enc, 1, pass, pass.descriptorSet, this._lastCompBG1, dynamicOffsets);
        enc.dispatchWorkgroups(Math.max(1, gx), Math.max(1, gy), Math.max(1, gz));
        ++this.numDispatches;
    }

    public uploadBuffer (dst: GPUBuffer, src: ArrayBufferView, dstOffset = 0): void {
        this._bridge.device.queue.writeBuffer(dst, dstOffset, src);
    }

    public copyTexture (encoder: GPUCommandEncoder, src: GPUTexture, dst: GPUTexture, pair: Readonly<CopyPair>): void {
        const mipCount = pair.mipLevels === INVALID_ID ? 1 : pair.mipLevels;
        const sliceCount = pair.numSlices === INVALID_ID ? 1 : pair.numSlices;
        for (let i = 0; i < mipCount; ++i) {
            this._copyTextureRegion(encoder, src, dst, pair.sourceMostDetailedMip + i, pair.targetMostDetailedMip + i,
                pair.sourceFirstSlice, pair.targetFirstSlice, sliceCount);
        }
    }

    public copyBuffer (encoder: GPUCommandEncoder, src: GPUBuffer, dst: GPUBuffer, size?: number, srcOffset = 0, dstOffset = 0): void {
        encoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size ?? Math.min(src.size - srcOffset, dst.size - dstOffset));
    }

    public resolveTexture (
        encoder: GPUCommandEncoder, resourceTable: WebGPUResourceTable, src: GPUTexture, dst: GPUTexture, resolveFlags: ResolveFlags,
    ): void {
        if (resolveFlags === ResolveFlags.NONE) return;
        if (src.sampleCount === 1) {
            this._copyTextureRegion(encoder, src, dst, 0, 0, 0, 0, 1);
        } else {
            if (resolveFlags !== ResolveFlags.COLOR) throw new Error('WebGPU multisample resolve requires a color attachment');
            encoder.beginRenderPass({ colorAttachments: [{
                view: resourceTable.getTextureView(src, { role: 'color-attachment' }),
                resolveTarget: resourceTable.getTextureView(dst, { role: 'resolve-target' }),
                loadOp: 'load',
                storeOp: 'discard',
            }] }).end();
        }
    }

    private _bindDrawStateFast (
        enc: GPURenderPassEncoder, pass: Pass, shader: Shader, ia: InputAssembler,
        indexFormat: GPUIndexFormat | undefined, localDS: DescriptorSet | null,
        dynamicOffsets?: readonly number[] | null,
    ): boolean {
        const targets = this._targets!;
        const passHash = pass.hash;
        const iaHash = ia.attributesHash;
        const vbs = ia.vertexBuffers;
        const vbCount = vbs.length;
        const vb0Stride = vbCount > 0 ? vbs[0].stride : 0;
        const rs = pass.rasterizerState as Pass['rasterizerState'] & { readonly isDepthBias?: boolean | number };
        const progInfo = this._bridge.getProgramLayoutInfo(pass.phaseID, pass.program);
        let list = this._psoFastCache.get(pass);
        if (list) {
            for (let i = 0; i < list.length; ++i) {
                const rec = list[i];
                if (rec.shader === shader && rec.targets === targets && rec.passHash === passHash
                    && rec.iaHash === iaHash && rec.indexFormat === indexFormat
                    && rec.progInfo === progInfo
                    && rec.depthBiasSlop === rs.depthBiasSlop && rec.depthBiasClamp === rs.depthBiasClamp
                    && rec.isDepthBias === rs.isDepthBias
                    && rec.vbCount === vbCount && rec.vb0Stride === vb0Stride
                    && (vbCount <= 1 || sameVBStrides(rec.vbStrides, vbs))) {
                    if (rec.backing) rec.backing.lastSerial = this._pipelineCache.serial;
                    if (this._lastRenderPSO !== rec.pipeline) {
                        enc.setPipeline(rec.pipeline);
                        this._lastRenderPSO = rec.pipeline;
                    }
                    if (rec.hasDepthStencil) this._setStencilRef(enc, rec.stencilRef);
                    if (rec.needsBlendColor) {
                        const bc = pass.blendState.blendColor;
                        const color = this._blendColor;
                        if (!this._hasBlendColor || color[0] !== bc.x || color[1] !== bc.y
                            || color[2] !== bc.z || color[3] !== bc.w) {
                            color[0] = bc.x; color[1] = bc.y; color[2] = bc.z; color[3] = bc.w;
                            enc.setBlendConstant(color);
                            this._hasBlendColor = true;
                        }
                    }
                    this._bindProgramGroupFast(enc, 1, progInfo.bgl1, progInfo.slots1, progInfo.dynCount1, pass.descriptorSet, dynamicOffsets);
                    this._bindProgramGroupFast(enc, 2, progInfo.bgl2, progInfo.slots2, progInfo.dynCount2, localDS, dynamicOffsets);
                    return true;
                }
            }
        }
        const bridge = this._bridge;
        const program = bridge.extractGraphicsProgram(shader);
        if (!program) return false;
        const { state, blendColor } = bridge.extractRenderState(pass, indexFormat);
        const streams = bridge.extractVertexLayouts(ia);
        const entry = this._pipelineCache.getOrCreateRenderPipeline(
            progInfo.pipelineLayout, program, state, streams, targets,
        );
        const { pipeline, hasDepthStencil, stencilRef } = entry;
        if (!list) {
            list = [];
            this._psoFastCache.set(pass, list);
        } else if (list.length >= 8) {
            list.length = 0;
        }
        let vbStrides: number[] | null = null;
        if (vbCount > 1) {
            vbStrides = new Array<number>(vbCount);
            for (let s = 0; s < vbCount; ++s) vbStrides[s] = vbs[s].stride;
        }
        list.push({
            shader, passHash, depthBiasSlop: rs.depthBiasSlop, depthBiasClamp: rs.depthBiasClamp,
            isDepthBias: rs.isDepthBias, iaHash, vbCount, vb0Stride, vbStrides, indexFormat,
            targets, pipeline, hasDepthStencil, stencilRef, needsBlendColor: blendColor !== null,
            progInfo, backing: entry._backing,
        });
        if (this._lastRenderPSO !== pipeline) {
            enc.setPipeline(pipeline);
            this._lastRenderPSO = pipeline;
        }
        if (hasDepthStencil) this._setStencilRef(enc, stencilRef);
        if (blendColor) {
            const color = this._blendColor;
            if (!this._hasBlendColor || color[0] !== blendColor[0] || color[1] !== blendColor[1]
                || color[2] !== blendColor[2] || color[3] !== blendColor[3]) {
                color[0] = blendColor[0]; color[1] = blendColor[1]; color[2] = blendColor[2]; color[3] = blendColor[3];
                enc.setBlendConstant(color);
                this._hasBlendColor = true;
            }
        }
        this._bindProgramGroupFast(enc, 1, progInfo.bgl1, progInfo.slots1, progInfo.dynCount1, pass.descriptorSet, dynamicOffsets);
        this._bindProgramGroupFast(enc, 2, progInfo.bgl2, progInfo.slots2, progInfo.dynCount2, localDS, dynamicOffsets);
        return true;
    }

    private _bindProgramGroupFast (
        enc: GPURenderPassEncoder, index: 1 | 2, bgl: GPUBindGroupLayout,
        slots: readonly CompiledSlotMeta[] | null, dynCount: number,
        ds: DescriptorSet | null, offsets?: readonly number[] | null,
    ): void {
        const group = this._bridge.extractBindGroupFast(bgl, slots, ds);
        if (!dynCount) {
            if (index === 1) {
                if (this._lastBG1 !== group) {
                    enc.setBindGroup(1, group);
                    this._lastBG1 = group;
                }
            } else if (this._lastBG2 !== group) {
                enc.setBindGroup(2, group);
                this._lastBG2 = group;
            }
            return;
        }
        if (this._dynOffsetsScratch.length < dynCount) this._dynOffsetsScratch = new Uint32Array(dynCount);
        for (let i = 0; i < dynCount; ++i) this._dynOffsetsScratch[i] = offsets?.[i] ?? 0;
        enc.setBindGroup(index, group, this._dynOffsetsScratch, 0, dynCount);
        if (index === 1) this._lastBG1 = null;
        else this._lastBG2 = null;
    }

    private _bindDrawState (
        enc: GPURenderPassEncoder, pass: Pass, program: WebGPUGraphicsProgramDesc,
        streams: readonly WebGPUVertexStreamLayout[], indexFormat: GPUIndexFormat | undefined, localDS: DescriptorSet | null,
        dynamicOffsets?: readonly number[] | null,
    ): void {
        const bridge = this._bridge;
        const layout = bridge.getPipelineLayout(pass.phaseID, pass.program);
        const { state, blendColor } = bridge.extractRenderState(pass, indexFormat);
        const { pipeline, hasDepthStencil, stencilRef } = this._pipelineCache.getOrCreateRenderPipeline(layout, program, state, streams, this._targets!);
        if (this._lastRenderPSO !== pipeline) {
            enc.setPipeline(pipeline);
            this._lastRenderPSO = pipeline;
        }
        if (hasDepthStencil) this._setStencilRef(enc, stencilRef);
        const color = this._blendColor;
        if (blendColor && (!this._hasBlendColor || color[0] !== blendColor[0] || color[1] !== blendColor[1]
            || color[2] !== blendColor[2] || color[3] !== blendColor[3])) {
            color[0] = blendColor[0]; color[1] = blendColor[1]; color[2] = blendColor[2]; color[3] = blendColor[3];
            enc.setBlendConstant(color);
            this._hasBlendColor = true;
        }
        this._lastBG1 = this._bindProgramGroup(enc, 1, pass, pass.descriptorSet, this._lastBG1, dynamicOffsets);
        this._lastBG2 = this._bindProgramGroup(enc, 2, pass, localDS, this._lastBG2, dynamicOffsets);
    }

    private _setStencilRef (enc: GPURenderPassEncoder, value: number): void {
        if (this._lastStencilRef === value) return;
        enc.setStencilReference(value);
        this._lastStencilRef = value;
    }

    private _bindProgramGroup (
        enc: GPURenderPassEncoder | GPUComputePassEncoder, index: 1 | 2, pass: Pass, ds: DescriptorSet | null,
        previous: GPUBindGroup | null, offsets?: readonly number[] | null,
    ): GPUBindGroup | null {
        const bridge = this._bridge;
        const frequency = index === 1 ? UpdateFrequency.PER_BATCH : UpdateFrequency.PER_INSTANCE;
        const group = bridge.extractBindGroup(pass.phaseID, pass.program, frequency, ds);
        const count = bridge.getProgramDynamicOffsetCount(pass.phaseID, pass.program, frequency);
        if (!count) {
            if (previous !== group) enc.setBindGroup(index, group);
            return group;
        }
        if (this._dynOffsetsScratch.length < count) this._dynOffsetsScratch = new Uint32Array(count);
        for (let i = 0; i < count; ++i) this._dynOffsetsScratch[i] = offsets?.[i] ?? 0;
        enc.setBindGroup(index, group, this._dynOffsetsScratch, 0, count);
        return null;
    }

    private _tryExecuteOpaqueBundle (
        queue: RenderQueue, sceneFlags: SceneFlags, offsets: readonly number[] | null, gfxDevice: Device | null,
    ): boolean {
        const g = globalThis as { __COCOS_WEBGPU_DISABLE_BUNDLE__?: boolean };
        if (g.__COCOS_WEBGPU_DISABLE_BUNDLE__) return false;
        const device = this._bridge.device;
        if (typeof device.createRenderBundleEncoder !== 'function') return false;
        if (offsets !== null || (sceneFlags & SceneFlags.REFLECTION_PROBE) !== 0) return false;
        const instances = queue.opaqueQueue.instances;
        const len = instances.length;
        if (len < 16 || !this._targets || !this._renderEncoder) return false;
        const bg0 = this._curBG0 ?? this._bridge.getEmptyBindGroup();
        const bg3 = this._curBG3 ?? this._bridge.getEmptyBindGroup();
        const bg0Res = this._curBG0Result;
        const bg3Res = this._curBG3Result;
        const bg0DynCount = bg0Res?.dynamicOffsetCount ?? 0;
        const bg3DynCount = bg3Res?.dynamicOffsetCount ?? 0;
        const resEpoch = getWebGPUResourceEpoch();
        const dsBindingEpoch = getDescriptorSetBindingEpoch();
        const evictEpoch = this._bridge.evictEpoch;
        const psoEpoch = this._psoEpoch;
        const queueVersion = (queue as RenderQueue & { __webgpuQueueVersion?: number }).__webgpuQueueVersion ?? 0;
        const targets = this._targets;

        const cached = this._bundleCache.get(queue);
        if (cached
            && cached.targets === targets
            && cached.bg0 === bg0
            && cached.bg3 === bg3
            && cached.resEpoch === resEpoch
            && cached.evictEpoch === evictEpoch
            && cached.psoEpoch === psoEpoch
            && cached.count === len
            && sameDynOffsets(cached.bg0DynOffsets, cached.bg0DynCount, bg0Res?.dynamicOffsets ?? null, bg0Res?.dynamicOffsetStart ?? 0, bg0DynCount)
            && sameDynOffsets(cached.bg3DynOffsets, cached.bg3DynCount, bg3Res?.dynamicOffsets ?? null, bg3Res?.dynamicOffsetStart ?? 0, bg3DynCount)) {
            let valid = queueVersion > 0 && cached.queueVersion === queueVersion && cached.dsBindingEpoch === dsBindingEpoch;
            if (!valid) {
                valid = true;
                const { subModels, passIndices, shaders, ias, iaHashes, passHashes, ds1Versions, ds2Versions, drawCounts } = cached;
                for (let i = 0; i < len; ++i) {
                    const inst = instances[i];
                    const sm = inst.subModel!;
                    const pi = inst.passIndex;
                    const sh = sm.shaders[pi];
                    const ia = sm.inputAssembler;
                    const pass = sm.passes[pi];
                    const ds1Ver = (pass.descriptorSet as unknown as { bindingVersion?: number } | null)?.bindingVersion ?? -1;
                    const ds2Ver = (sm.descriptorSet as unknown as { bindingVersion?: number } | null)?.bindingVersion ?? -1;
                    const di = ia.drawInfo;
                    const elemCount = ia.indexBuffer ? di.indexCount : di.vertexCount;
                    if (subModels[i] !== sm || passIndices[i] !== pi || shaders[i] !== sh || ias[i] !== ia
                        || iaHashes[i] !== ia.attributesHash || passHashes[i] !== pass.hash
                        || ds1Versions[i] !== ds1Ver || ds2Versions[i] !== ds2Ver || drawCounts[i] !== elemCount) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    cached.queueVersion = queueVersion;
                    cached.dsBindingEpoch = dsBindingEpoch;
                }
            }
            if (valid) {
                const psoSerial = this._pipelineCache.serial;
                for (let i = 0; i < cached.usedPsoBackings.length; ++i) cached.usedPsoBackings[i].lastSerial = psoSerial;
                const bridgeSerial = this._bridge.serial;
                if (bridgeSerial - cached.lastBgTouchSerial >= 32) {
                    for (let i = 0; i < cached.usedBgEntries.length; ++i) cached.usedBgEntries[i].lastSerial = bridgeSerial;
                    cached.lastBgTouchSerial = bridgeSerial;
                }
                this._replayBundle(cached);
                return true;
            }
        }

        const built = this._buildOpaqueBundle(
            instances, targets, bg0, bg0Res, bg3, bg3Res, resEpoch, evictEpoch, psoEpoch, queueVersion, dsBindingEpoch, gfxDevice,
        );
        if (!built) {
            this._bundleCache.delete(queue);
            return false;
        }
        this._bundleCache.set(queue, built);
        this._replayBundle(built);
        return true;
    }

    private _replayBundle (entry: RenderBundleCacheEntry): void {
        const enc = this._renderEncoder!;
        if (entry.hasDepthStencil) this._setStencilRef(enc, entry.stencilRef);
        enc.executeBundles([entry.bundle]);
        this.numDrawCalls += entry.numDrawCalls;
        this.numInstances += entry.numInstances;
        this.numTris += entry.numTris;
        // WebGPU spec: executeBundles invalidates pass encoder pipeline, bind groups, and vertex/index buffers.
        this._lastRenderPSO = null;
        this._lastBG0 = this._lastBG1 = this._lastBG2 = this._lastBG3 = null;
        this._lastVBBufs.length = 0;
        this._lastVBOffsets.length = 0;
        this._lastVBSizes.length = 0;
        this._lastIBBuf = null;
        this._lastIBOffset = -1;
        this._lastIBSize = -1;
        this._lastIBFormat = undefined;
    }

    private _buildOpaqueBundle (
        instances: RenderDrawQueue['instances'],
        targets: WebGPURenderTargetSignature,
        bg0: GPUBindGroup, bg0Res: WebGPUPassBindResult | null,
        bg3: GPUBindGroup, bg3Res: WebGPUPassBindResult | null,
        resEpoch: number, evictEpoch: number, psoEpoch: number, queueVersion: number, dsBindingEpoch: number,
        gfxDevice: Device | null,
    ): RenderBundleCacheEntry | null {
        const len = instances.length;
        const bridge = this._bridge;
        const batcher = this._particleBatcher;
        const bundleEnc = bridge.device.createRenderBundleEncoder({
            colorFormats: targets.colorFormats,
            depthStencilFormat: targets.depthStencilFormat ?? undefined,
            sampleCount: targets.sampleCount,
            depthReadOnly: targets.depthReadOnly,
            stencilReadOnly: targets.stencilReadOnly,
        });

        const bg0DynCount = bg0Res?.dynamicOffsetCount ?? 0;
        let bg0DynOffsets: Uint32Array | null = null;
        if (bg0DynCount > 0 && bg0Res) {
            bg0DynOffsets = bg0Res.dynamicOffsets.slice(bg0Res.dynamicOffsetStart, bg0Res.dynamicOffsetStart + bg0DynCount);
            bundleEnc.setBindGroup(0, bg0, bg0DynOffsets, 0, bg0DynCount);
        } else {
            bundleEnc.setBindGroup(0, bg0);
        }

        const bg3DynCount = bg3Res?.dynamicOffsetCount ?? 0;
        let bg3DynOffsets: Uint32Array | null = null;
        if (bg3DynCount > 0 && bg3Res) {
            bg3DynOffsets = bg3Res.dynamicOffsets.slice(bg3Res.dynamicOffsetStart, bg3Res.dynamicOffsetStart + bg3DynCount);
            bundleEnc.setBindGroup(3, bg3, bg3DynOffsets, 0, bg3DynCount);
        } else {
            bundleEnc.setBindGroup(3, bg3);
        }

        const subModels = new Array<unknown>(len);
        const passIndices = new Uint8Array(len);
        const shaders = new Array<Shader>(len);
        const ias = new Array<InputAssembler>(len);
        const iaHashes = new Uint32Array(len);
        const passHashes = new Uint32Array(len);
        const ds1Versions = new Int32Array(len);
        const ds2Versions = new Int32Array(len);
        const drawCounts = new Uint32Array(len);
        const psoBackingSet = new Set<{ lastSerial: number }>();
        const bgEntrySet = new Set<{ lastSerial: number }>();

        let lastPSO: GPURenderPipeline | null = null;
        let lastBG1: GPUBindGroup | null = null;
        let lastBG2: GPUBindGroup | null = null;
        const lastVBBufs: (GPUBuffer | null)[] = [];
        const lastVBOffsets: number[] = [];
        const lastVBSizes: number[] = [];
        let lastIBBuf: GPUBuffer | null = null;
        let lastIBOffset = -1;
        let lastIBSize = -1;
        let lastIBFormat: GPUIndexFormat | undefined;

        let sharedStencilRef = -1;
        let hasDepthStencil = false;
        let numDrawCalls = 0;
        let numInstances = 0;
        let numTris = 0;
        const slice = this._sliceScratch;

        for (let i = 0; i < len; ++i) {
            const inst = instances[i];
            if (batcher && gfxDevice && batcher(gfxDevice, instances, i, len)) {
                return null;
            }
            const sm = inst.subModel!;
            const pi = inst.passIndex;
            const pass = sm.passes[pi];
            const shader = sm.shaders[pi];
            const ia = sm.inputAssembler;
            if (!shader || !ia || ia.indirectBuffer) return null;

            const ds1Ver = (pass.descriptorSet as unknown as { bindingVersion?: number } | null)?.bindingVersion;
            const ds2Ver = (sm.descriptorSet as unknown as { bindingVersion?: number } | null)?.bindingVersion;
            if (ds1Ver === undefined || ds2Ver === undefined) return null;

            const ib = ia.indexBuffer;
            const indexFormat: GPUIndexFormat | undefined = ib ? (ib.stride === 4 ? 'uint32' : 'uint16') : undefined;
            const program = bridge.extractGraphicsProgram(shader);
            if (!program) return null;
            const progInfo = bridge.getProgramLayoutInfo(pass.phaseID, pass.program);

            const { state, blendColor } = bridge.extractRenderState(pass, indexFormat);
            if (blendColor !== null) return null;
            const streams = bridge.extractVertexLayouts(ia);
            const psoEntry = this._pipelineCache.getOrCreateRenderPipeline(
                progInfo.pipelineLayout, program, state, streams, targets,
            );
            if (psoEntry.hasDepthStencil) {
                hasDepthStencil = true;
                if (sharedStencilRef === -1) sharedStencilRef = psoEntry.stencilRef;
                else if (sharedStencilRef !== psoEntry.stencilRef) return null;
            }
            if (psoEntry._backing) psoBackingSet.add(psoEntry._backing);

            if (lastPSO !== psoEntry.pipeline) {
                bundleEnc.setPipeline(psoEntry.pipeline);
                lastPSO = psoEntry.pipeline;
            }

            const g1 = bridge.extractBindGroupFastWithEntry(progInfo.bgl1, progInfo.slots1, pass.descriptorSet);
            if (g1.cacheEntry) bgEntrySet.add(g1.cacheEntry);
            if (lastBG1 !== g1.group) {
                if (progInfo.dynCount1 > 0) {
                    if (this._dynOffsetsScratch.length < progInfo.dynCount1) this._dynOffsetsScratch = new Uint32Array(progInfo.dynCount1);
                    this._dynOffsetsScratch.fill(0, 0, progInfo.dynCount1);
                    bundleEnc.setBindGroup(1, g1.group, this._dynOffsetsScratch, 0, progInfo.dynCount1);
                } else {
                    bundleEnc.setBindGroup(1, g1.group);
                }
                lastBG1 = g1.group;
            }

            const g2 = bridge.extractBindGroupFastWithEntry(progInfo.bgl2, progInfo.slots2, sm.descriptorSet);
            if (g2.cacheEntry) bgEntrySet.add(g2.cacheEntry);
            if (lastBG2 !== g2.group) {
                if (progInfo.dynCount2 > 0) {
                    if (this._dynOffsetsScratch.length < progInfo.dynCount2) this._dynOffsetsScratch = new Uint32Array(progInfo.dynCount2);
                    this._dynOffsetsScratch.fill(0, 0, progInfo.dynCount2);
                    bundleEnc.setBindGroup(2, g2.group, this._dynOffsetsScratch, 0, progInfo.dynCount2);
                } else {
                    bundleEnc.setBindGroup(2, g2.group);
                }
                lastBG2 = g2.group;
            }

            const vbs = ia.vertexBuffers;
            for (let v = 0; v < vbs.length; ++v) {
                if (bridge.unwrapBufferSliceInto(vbs[v], slice)) {
                    const buf = slice.buffer!;
                    if (lastVBBufs[v] !== buf || lastVBOffsets[v] !== slice.offset || lastVBSizes[v] !== slice.size) {
                        bundleEnc.setVertexBuffer(v, buf, slice.offset, slice.size);
                        lastVBBufs[v] = buf;
                        lastVBOffsets[v] = slice.offset;
                        lastVBSizes[v] = slice.size;
                    }
                }
            }
            let hasIndex = false;
            if (ib && bridge.unwrapBufferSliceInto(ib, slice)) {
                const buf = slice.buffer!;
                if (lastIBBuf !== buf || lastIBOffset !== slice.offset || lastIBSize !== slice.size || lastIBFormat !== indexFormat) {
                    bundleEnc.setIndexBuffer(buf, indexFormat!, slice.offset, slice.size);
                    lastIBBuf = buf;
                    lastIBOffset = slice.offset;
                    lastIBSize = slice.size;
                    lastIBFormat = indexFormat;
                }
                hasIndex = true;
            }

            const di = ia.drawInfo;
            const count = di.instanceCount > 0 ? di.instanceCount : 1;
            if (hasIndex) bundleEnc.drawIndexed(di.indexCount, count, di.firstIndex, di.vertexOffset, di.firstInstance);
            else bundleEnc.draw(di.vertexCount, count, di.firstVertex, di.firstInstance);
            ++numDrawCalls;
            numInstances += count;
            const elemCount = hasIndex ? di.indexCount : di.vertexCount;
            numTris += Math.floor(elemCount / 3) * Math.max(count, 1);

            subModels[i] = sm;
            passIndices[i] = pi;
            shaders[i] = shader;
            ias[i] = ia;
            iaHashes[i] = ia.attributesHash;
            passHashes[i] = pass.hash;
            ds1Versions[i] = ds1Ver;
            ds2Versions[i] = ds2Ver;
            drawCounts[i] = elemCount;
        }

        return {
            bundle: bundleEnc.finish(),
            targets,
            bg0,
            bg0DynOffsets,
            bg0DynCount,
            bg3,
            bg3DynOffsets,
            bg3DynCount,
            resEpoch,
            evictEpoch,
            psoEpoch,
            queueVersion,
            dsBindingEpoch,
            hasDepthStencil,
            stencilRef: sharedStencilRef === -1 ? 0 : sharedStencilRef,
            count: len,
            numDrawCalls,
            numInstances,
            numTris,
            subModels,
            passIndices,
            shaders,
            ias,
            iaHashes,
            passHashes,
            ds1Versions,
            ds2Versions,
            drawCounts,
            usedPsoBackings: Array.from(psoBackingSet),
            usedBgEntries: Array.from(bgEntrySet),
            lastBgTouchSerial: bridge.serial,
        };
    }

    private _recordDrawQueue (queue: RenderDrawQueue, offsets: readonly number[] | null, gfxDevice: Device | null): void {
        const { instances } = queue;
        const batcher = offsets ? null : this._particleBatcher;
        for (let i = 0; i < instances.length; ++i) {
            const instance = instances[i];
            const subModel = instance.subModel!;
            const { passIndex } = instance;
            const batch = batcher && gfxDevice ? batcher(gfxDevice, instances, i, instances.length) : null;
            if (batch) i = batch.last;
            this.drawWithPass(subModel.passes[passIndex], subModel.shaders[passIndex], batch?.ia ?? subModel.inputAssembler, subModel.descriptorSet, offsets);
        }
    }

    private _recordInstancingQueue (queue: RenderInstancingQueue, offsets: readonly number[] | null): void {
        const { instanceBuffers } = queue;
        for (let i = 0; i < instanceBuffers.length; ++i) {
            const { hasPendingModels, pass, instances, dynamicOffsets } = instanceBuffers[i];
            if (!hasPendingModels) continue;
            for (let j = 0; j < instances.length; ++j) {
                const item = instances[j];
                if (item.count) this.drawWithPass(pass, item.shader, item.ia, item.descriptorSet, offsets ?? dynamicOffsets, item.count);
            }
        }
    }

    private _growClearRing (): void {
        const device = this._bridge.device;
        if (!this._clearBGL) {
            this._clearBGL = device.createBindGroupLayout({ entries: [{
                binding: 0,
                visibility: STAGE_VERTEX_FRAGMENT,
                buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: CLEAR_SIZE },
            }] });
            this._clearLayout = device.createPipelineLayout({ bindGroupLayouts: [this._clearBGL] });
        }
        const capacity = this._clearRingCapacity ? this._clearRingCapacity * 2 : 16;
        const buffer = device.createBuffer({ size: capacity * CLEAR_STRIDE, usage: BUF_USAGE_UNIFORM | BUF_USAGE_COPY_DST });
        this._clearBG = device.createBindGroup({ layout: this._clearBGL, entries: [{ binding: 0, resource: { buffer, size: CLEAR_SIZE } }] });
        if (this._clearRingBuf) this._retiredClearBufs.push(this._clearRingBuf);
        this._clearRingBuf = buffer;
        this._clearRingCapacity = capacity;
    }

    private _getClearPipeline (targets: WebGPURenderTargetSignature, colorMask: number, depth: boolean, stencil: boolean): GPURenderPipeline {
        const { colorFormats, depthStencilFormat, sampleCount } = targets;
        for (let i = 0; i < this._clearPipelines.length; ++i) {
            const cached = this._clearPipelines[i];
            if (cached.colorMask === colorMask && cached.depth === depth && cached.stencil === stencil
                && cached.targets.sampleCount === sampleCount && cached.targets.depthStencilFormat === depthStencilFormat
                && sameFormats(cached.targets.colorFormats, colorFormats)) return cached.pipeline;
        }
        const module = this._getClearShader(colorFormats);
        const desc: GPURenderPipelineDescriptor = {
            layout: this._clearLayout!,
            vertex: { module, entryPoint: 'vs' },
            multisample: { count: sampleCount },
        };
        if (colorFormats.length) {
            desc.fragment = {
                module,
                entryPoint: 'fs',
                targets: colorFormats.map((format, i) => ({ format, writeMask: colorMask & (1 << i) ? 0xF : 0 })),
            };
        }
        if (depthStencilFormat) {
            const face: GPUStencilFaceState | undefined = stencil ? { passOp: 'replace' } : undefined;
            desc.depthStencil = {
                format: depthStencilFormat,
                depthWriteEnabled: depth,
                depthCompare: 'always',
                stencilFront: face,
                stencilBack: face,
                stencilWriteMask: stencil ? 0xFF : 0,
            };
        }
        const pipeline = this._bridge.device.createRenderPipeline(desc);
        this._clearPipelines.push({ targets: { colorFormats: colorFormats.slice(), depthStencilFormat, sampleCount }, colorMask, depth, stencil, pipeline });
        return pipeline;
    }

    private _getClearShader (formats: readonly GPUTextureFormat[]): GPUShaderModule {
        const count = Math.min(formats.length, CLEAR_COLOR_COUNT);
        let key = `${count}:`;
        let fields = '';
        let writes = '';
        for (let i = 0; i < count; ++i) {
            const format = formats[i];
            const type = format.endsWith('uint') ? 'u32' : format.endsWith('sint') ? 'i32' : 'f32';
            key += type;
            fields += `    @location(${i}) color${i}: vec4<${type}>,\n`;
            writes += `    result.color${i} = vec4<${type}>(values.colors[${i}]);\n`;
        }
        let module = this._clearShaders.get(key);
        if (!module) {
            const fragment = count ? `\nstruct ClearOutput {\n${fields}}\n@fragment fn fs() -> ClearOutput {\n    var result: ClearOutput;\n${writes}    return result;\n}` : '';
            module = this._bridge.device.createShaderModule({ code: CLEAR_VERTEX + fragment });
            this._clearShaders.set(key, module);
        }
        return module;
    }

    private _copyTextureRegion (
        encoder: GPUCommandEncoder, src: GPUTexture, dst: GPUTexture, srcMip: number, dstMip: number,
        srcSlice: number, dstSlice: number, sliceCount: number,
    ): void {
        const source = this._copySource ??= { texture: src, mipLevel: 0, origin: { z: 0 } };
        const destination = this._copyDestination ??= { texture: dst, mipLevel: 0, origin: { z: 0 } };
        source.texture = src;
        source.mipLevel = srcMip;
        source.origin.z = srcSlice;
        destination.texture = dst;
        destination.mipLevel = dstMip;
        destination.origin.z = dstSlice;
        const extent = this._copyExtent;
        extent.width = Math.min(mipSize(src.width, srcMip), mipSize(dst.width, dstMip));
        extent.height = Math.min(mipSize(src.height, srcMip), mipSize(dst.height, dstMip));
        extent.depthOrArrayLayers = sliceCount;
        encoder.copyTextureToTexture(source, destination, extent);
    }
}
