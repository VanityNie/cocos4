/*
 Copyright (c) 2026 Xiamen Yaji Software Co., Ltd.

 https://www.cocos.com/

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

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

import type { DrawBatch2D } from '../../2d/renderer/draw-batch';
import type { Attribute, DescriptorSet, InputAssembler, Rect, Shader } from '../../gfx';
import type { Pass } from '../../render-scene/core/pass';
import type { Model } from '../../render-scene/scene/model';
import type { Blit, Dispatch, IndirectDraw } from '../custom/render-graph';
import { SceneFlags } from '../custom/types';
import type { UpdateFrequency } from '../custom/types';
import { UBOLocalEnum } from '../define';
import type { RenderDrawQueue, RenderInstancingQueue, RenderQueue } from '../custom/web-pipeline-types';
import type { GeometryRenderer } from '../geometry-renderer';
import { batchParticleDraws } from '../particle-instance-stream';
import type { PipelineSceneData } from '../pipeline-scene-data';
import type { WebGPUBuiltinQuads, WebGPUPartialClear } from './webgpu-builtin-quads';
import type { WebGPUTextureSamplingOverrides } from './webgpu-format-utils';
import type { WebGPUBufferSlice, WebGPUPassBindResult } from './webgpu-pass-binding-table';
import type {
    WebGPUPipelineCache,
    WebGPURenderPipelineEntry,
    WebGPURenderTargetSignature,
    WebGPUVertexStreamLayout,
} from './webgpu-pipeline-cache';
import { stridesMatch } from './webgpu-scene-bridge';
import type { WebGPUCompiledSetInfo, WebGPUExtractedDrawBindings, WebGPUProgramLayoutInfo, WebGPUSceneBridge } from './webgpu-scene-bridge';

export type WebGPUPassBindingSnapshot = Readonly<WebGPUPassBindResult>;

export interface WebGPUFrameDrawStats {
    drawCalls: number;
    indirectDrawCalls: number;
    instances: number;
    triangles: number;
}

export interface WebGPUQueueBindings {
    readonly passBinding: WebGPUPassBindingSnapshot | null;
    readonly phaseBinding: WebGPUPassBindingSnapshot | null;
    readonly storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>;
    readonly samplingOverrides?: ReadonlyMap<UpdateFrequency, WebGPUTextureSamplingOverrides>;
}

export interface WebGPUBundleQueueContext {
    readonly queue: RenderQueue;
    readonly flags: SceneFlags;
    readonly bindings: WebGPUQueueBindings;
    readonly targetSignature: WebGPURenderTargetSignature;
    readonly stats: WebGPUFrameDrawStats;
}

export interface WebGPUBundleHook {
    tryExecuteQueue (pass: GPURenderPassEncoder, ctx: WebGPUBundleQueueContext): boolean;
}

type BindingEncoder = Pick<GPURenderPassEncoder, 'setBindGroup'>;
type Scissor = [number, number, number, number];
type Viewport = [...Scissor, number, number];
type ParticleBatches = ReadonlyMap<RenderDrawQueue, ReadonlyMap<number, { ia: InputAssembler; last: number }>>;

interface L1RenderPipelineEntry {
    readonly targetKey: string;
    readonly passHash: number;
    readonly attrHash: number;
    readonly shader: Shader;
    readonly pipelineLayout: GPUPipelineLayout;
    readonly indexFormat: GPUIndexFormat | undefined;
    readonly depthBiasEnabled: boolean;
    readonly depthBias: number;
    readonly depthBiasSlop: number;
    readonly depthBiasClamp: number;
    readonly attrs: readonly Attribute[];
    readonly strides: readonly number[];
    readonly entry: WebGPURenderPipelineEntry;
    readonly needsBlendColor: boolean;
}

const NO_LIGHT_OFFSET = 0xFFFFFFFF;
const EMPTY_OFFSETS = new Uint32Array();

function attributesMatch (a: readonly Attribute[], b: readonly Attribute[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; ++i) {
        const left = a[i];
        const right = b[i];
        if (left.name !== right.name || left.format !== right.format || left.stream !== right.stream
            || left.isInstanced !== right.isInstanced || left.isNormalized !== right.isNormalized || left.location !== right.location) {
            return false;
        }
    }
    return true;
}

export class WebGPUDrawRecorder {
    public readonly stats: WebGPUFrameDrawStats = { drawCalls: 0, indirectDrawCalls: 0, instances: 0, triangles: 0 };

    private _renderPass!: GPURenderPassEncoder;
    private _computePass!: GPUComputePassEncoder;
    private _targetSignature!: WebGPURenderTargetSignature;
    private _pipeline: GPURenderPipeline | GPUComputePipeline | null = null;
    private readonly _bindGroups = Array.from({ length: 4 }, () => ({ group: null as GPUBindGroup | null, offsets: EMPTY_OFFSETS, count: 0 }));
    private readonly _vertexBuffers: (WebGPUBufferSlice | null)[] = [];
    private _indexBuffer: WebGPUBufferSlice | null = null;
    private _indexFormat: GPUIndexFormat | undefined;
    private _stencilRef: number | undefined;
    private _viewport: Viewport | undefined;
    private _scissor: Scissor | undefined;
    private _dynamicOffsets = EMPTY_OFFSETS;
    private readonly _lightOffset = [0];
    private _lastPhaseID = -1;
    private _lastProgram = '';
    private _lastBindings: WebGPUQueueBindings | null = null;
    private _lastLayoutInfo: WebGPUProgramLayoutInfo | null = null;
    private _pipelineL1ByPass = new WeakMap<Pass, L1RenderPipelineEntry[]>();
    private _targetKey = '';
    private _particleBatches?: ParticleBatches;

    constructor (
        private readonly _bridge: WebGPUSceneBridge,
        private readonly _pipelines: WebGPUPipelineCache,
        private readonly _quads: WebGPUBuiltinQuads,
        private readonly _bundleHook?: WebGPUBundleHook,
    ) {}

    public static indirectStride (ia: InputAssembler | null, offset: number, count: number, stride: number): number {
        if ((count >>> 0) !== count || (offset >>> 0) !== offset || (stride >>> 0) !== stride || offset % 4 || stride % 4) {
            throw new Error('Invalid WebGPU indirect draw range');
        }
        if (!count) return 0;
        if (!ia) throw new Error('Missing WebGPU indirect draw input assembler');
        const size = ia.indexBuffer ? 20 : 16;
        if (stride && stride < size) throw new Error('Invalid WebGPU indirect draw range');
        return stride || size;
    }

    public static indirectByteOffset (
        slice: WebGPUBufferSlice | null, ia: InputAssembler | null, offset = 0, count = 1, stride = 0, name = 'InputAssembler',
    ): number {
        const step = WebGPUDrawRecorder.indirectStride(ia, offset, count, stride);
        if (!step) return -1;
        if (!slice) throw new Error(`Missing WebGPU indirect buffer "${name}"`);
        const { buffer } = slice;
        if (typeof buffer.usage === 'number' && !(buffer.usage & 0x0100)) throw new Error('Invalid WebGPU indirect buffer usage');
        const size = ia!.indexBuffer ? 20 : 16;
        const absOffset = slice.offset + offset;
        const end = offset + (count - 1) * step + size;
        if (absOffset < 0 || absOffset % 4 !== 0 || !Number.isSafeInteger(slice.offset + end)
            || end > slice.size || (typeof buffer.size === 'number' && slice.offset + end > buffer.size)) {
            throw new Error('Invalid WebGPU indirect draw range');
        }
        return absOffset;
    }

    public setParticleBatches (batches?: ParticleBatches): void {
        this._particleBatches = batches;
    }

    public static snapshotBinding (result: WebGPUPassBindResult | null): WebGPUPassBindingSnapshot | null {
        return result && { ...result };
    }

    public beginRenderPass (pass: GPURenderPassEncoder, targetSignature: WebGPURenderTargetSignature): void {
        this._renderPass = pass;
        this._targetSignature = targetSignature;
        this._targetKey = `${targetSignature.sampleCount}|${targetSignature.depthStencilFormat ?? ''}|${targetSignature.depthReadOnly ? 1 : 0}|${targetSignature.stencilReadOnly ? 1 : 0}|${targetSignature.colorFormats.join(',')}`;
        this.resetPassState();
    }

    public beginComputePass (pass: GPUComputePassEncoder): void {
        this._computePass = pass;
        this.resetPassState();
    }

    public resetPassState (): void {
        this._pipeline = null;
        for (const binding of this._bindGroups) binding.group = null;
        this._vertexBuffers.length = 0;
        this._indexBuffer = null;
        this._indexFormat = undefined;
        this._stencilRef = this._viewport = this._scissor = undefined;
        this._lastPhaseID = -1;
        this._lastProgram = '';
        this._lastBindings = null;
        this._lastLayoutInfo = null;
    }

    public clearPipelineL1Cache (): void {
        this._pipelineL1ByPass = new WeakMap();
    }

    public resetFrameStats (): void {
        this.stats.drawCalls = this.stats.indirectDrawCalls = this.stats.instances = this.stats.triangles = 0;
    }

    public setViewport (x: number, y: number, width: number, height: number, minDepth = 0, maxDepth = 1): void {
        const viewport = this._viewport;
        if (viewport && viewport[0] === x && viewport[1] === y && viewport[2] === width && viewport[3] === height
            && viewport[4] === minDepth && viewport[5] === maxDepth) return;
        this._renderPass.setViewport(x, y, width, height, minDepth, maxDepth);
        this._viewport = [x, y, width, height, minDepth, maxDepth];
    }

    public setScissorRect (x: number, y: number, width: number, height: number): void {
        const scissor = this._scissor;
        if (scissor && scissor[0] === x && scissor[1] === y && scissor[2] === width && scissor[3] === height) return;
        this._renderPass.setScissorRect(x, y, width, height);
        this._scissor = [x, y, width, height];
    }

    public recordRenderQueue (queue: RenderQueue, flags: SceneFlags, bindings: WebGPUQueueBindings): void {
        if (this._bundleHook?.tryExecuteQueue(this._renderPass, { queue, flags, bindings, targetSignature: this._targetSignature, stats: this.stats })) {
            this.resetPassState();
            return;
        }
        const probe = flags & SceneFlags.REFLECTION_PROBE ? queue.probeQueue : null;
        this._lightOffset[0] = queue.lightByteOffset;
        const lightOffsets = queue.lightByteOffset === NO_LIGHT_OFFSET ? undefined : this._lightOffset;
        probe?.applyMacro();
        try {
            if (flags & (SceneFlags.OPAQUE | SceneFlags.MASK)) {
                this._recordDrawQueue(queue.opaqueQueue, bindings, lightOffsets);
                this._recordInstancingQueue(queue.opaqueInstancingQueue, bindings, lightOffsets);
            }
            if (flags & SceneFlags.BLEND) {
                this._recordInstancingQueue(queue.transparentInstancingQueue, bindings, lightOffsets);
                this._recordDrawQueue(queue.transparentQueue, bindings, lightOffsets);
            }
        } finally {
            probe?.removeMacro();
        }
    }

    public recordUI (batches: readonly DrawBatch2D[], visibility: number, phaseID: number, bindings: WebGPUQueueBindings): void {
        for (const batch of batches) {
            if (!(visibility & batch.visFlags) || !batch.inputAssembler) continue;
            const localOffset = this._resolveLocalPoolOffset(batch.model, batch.descriptorSet);
            for (let i = 0; i < batch.shaders.length; ++i) {
                const pass = batch.passes[i];
                if (pass.phaseID !== phaseID) continue;
                this._recordInput(pass, batch.shaders[i], batch.inputAssembler, batch.descriptorSet, bindings, undefined, undefined, localOffset);
            }
        }
    }

    public recordBlit (blit: Blit, bindings: WebGPUQueueBindings, local: DescriptorSet | null = null): void {
        const pass = blit.material!.passes[blit.passID];
        const draw = this._quads.fullscreenBindings;
        const topology = this._bindRenderDraw(pass, pass.getShaderVariant(), null, this._quads.fullscreenVertexLayouts, draw, local, bindings);
        this._quads.drawBlit(this._renderPass);
        this._countDraw(topology, draw.drawInfo.indexCount, 1);
    }

    public recordIndirectDraw (draw: IndirectDraw, indirectSlice: WebGPUBufferSlice | null, bindings: WebGPUQueueBindings): void {
        const { inputAssembler: ia, indirectOffset, drawCount, stride, indirectBufferName } = draw;
        const step = WebGPUDrawRecorder.indirectStride(ia, indirectOffset, drawCount, stride);
        if (!step) return;
        let offset = WebGPUDrawRecorder.indirectByteOffset(indirectSlice, ia, indirectOffset, drawCount, stride, indirectBufferName);
        const pass = draw.material?.passes[draw.passID];
        if (!pass) throw new Error(`Missing WebGPU indirect draw material pass ${draw.passID}`);
        const { buffer } = indirectSlice!;
        const indexed = !!ia!.indexBuffer;
        const extracted = this._bridge.extractDrawBindings(ia!);
        this._bindRenderDraw(pass, pass.getShaderVariant(), ia, null, extracted, null, bindings);
        for (let i = 0; i < drawCount; ++i, offset += step) {
            if (indexed) this._renderPass.drawIndexedIndirect(buffer, offset);
            else this._renderPass.drawIndirect(buffer, offset);
        }
        this.stats.drawCalls += drawCount;
        this.stats.indirectDrawCalls += drawCount;
    }

    public recordModels (models: readonly Model[], bindings: WebGPUQueueBindings): void {
        for (const model of models) {
            for (const subModel of model.subModels) {
                const localOffset = this._resolveLocalPoolOffset(model, subModel.descriptorSet);
                for (let i = 0; i < subModel.passes.length; ++i) {
                    this._recordInput(subModel.passes[i], subModel.shaders[i], subModel.inputAssembler, subModel.descriptorSet, bindings, undefined, undefined, localOffset);
                }
            }
        }
    }

    public recordGeometry (renderer: GeometryRenderer, sceneData: PipelineSceneData, bindings: WebGPUQueueBindings): void {
        const { geometryRendererPasses: passes, geometryRendererShaders: shaders } = sceneData;
        const { lines, dashedLines, triangles } = renderer['_buffers'];
        let passIndex = 0;
        for (const buffers of [lines, dashedLines, triangles]) {
            for (let i = 0; i < buffers.length; ++i) {
                const buffer = buffers[i];
                const passCount = i === 0 ? 1 : 2;
                if (!buffer.empty()) {
                    for (let j = passIndex; j < passIndex + passCount; ++j) {
                        this._recordInput(passes[j], shaders[j], buffer._inputAssembler, null, bindings, undefined, buffer.getCount());
                    }
                }
                passIndex += passCount;
            }
        }
        renderer.reset();
    }

    public recordProfiler (profiler: Model | null, showStatistics: boolean, area: Readonly<Rect>, bindings: WebGPUQueueBindings): void {
        if (!showStatistics || !profiler?.enabled) return;
        const subModel = profiler.subModels[0];
        const localOffset = this._resolveLocalPoolOffset(profiler, subModel.descriptorSet);
        this.setViewport(0, 0, area.width, area.height);
        this.setScissorRect(area.x, area.y, area.width, area.height);
        this._recordInput(subModel.passes[0], subModel.shaders[0], subModel.inputAssembler, subModel.descriptorSet, bindings, undefined, undefined, localOffset);
    }

    public recordPartialClear (clear: WebGPUPartialClear): void {
        this._quads.drawPartialClear(this._renderPass, clear);
        this.resetPassState();
        this._countDraw('triangle-list', 6, 1);
    }

    public recordComputeQueue (dispatches: readonly Dispatch[], bindings: WebGPUQueueBindings): void {
        for (const item of dispatches) this.dispatch(item, bindings);
    }

    public dispatch (item: Dispatch, bindings: WebGPUQueueBindings): void {
        const pass = item.material!.passes[item.passID];
        const shader = pass.getShaderVariant();
        const program = shader && this._bridge.extractComputeProgram(shader);
        if (!program) throw new Error(`No WebGPU compute program for ${pass.program}`);
        const layoutInfo = this._getLayoutInfo(pass, bindings);
        const { pipeline } = this._pipelines.getOrCreateComputePipeline(layoutInfo.pipelineLayout, program);
        const encoder = this._computePass;
        if (this._pipeline !== pipeline) {
            encoder.setPipeline(pipeline);
            this._pipeline = pipeline;
        }
        this._bindDrawGroups(encoder, pass, null, bindings, layoutInfo);
        encoder.dispatchWorkgroups(item.threadGroupCountX, item.threadGroupCountY, item.threadGroupCountZ);
    }

    private _resolveLocalPoolOffset (model: Model | null | undefined, ds?: DescriptorSet | null): number {
        const bound = ds?.getBuffer(UBOLocalEnum.BINDING);
        if (bound && bound !== model?.peekLocalBuffer) return -1;
        const pool = this._bridge.localUniformPool;
        const localOffset = pool && model ? pool.getDynamicOffset(model) : -1;
        if (localOffset < 0 && !this._particleBatches) model?.flushLocalBuffer();
        return localOffset;
    }

    private _recordDrawQueue (queue: RenderDrawQueue, bindings: WebGPUQueueBindings, lightOffsets?: readonly number[]): void {
        const { instances } = queue;
        const batches = lightOffsets ? undefined : this._particleBatches?.get(queue);
        for (let i = 0; i < instances.length; ++i) {
            const { subModel, passIndex } = instances[i];
            const model = subModel!;
            const localOffset = this._resolveLocalPoolOffset(model.owner, model.descriptorSet);
            const pass = model.passes[passIndex];
            const batch = lightOffsets || this._particleBatches ? batches?.get(i) : batchParticleDraws(pass.device, instances, i, instances.length);
            if (batch) i = batch.last;
            this._recordInput(pass, model.shaders[passIndex], batch?.ia ?? model.inputAssembler, model.descriptorSet, bindings, lightOffsets, undefined, localOffset);
        }
    }

    private _recordInstancingQueue (queue: RenderInstancingQueue, bindings: WebGPUQueueBindings, lightOffsets?: readonly number[]): void {
        for (const buffer of queue.instanceBuffers) {
            if (!buffer.hasPendingModels) continue;
            const hasLocal = this._getLayoutInfo(buffer.pass, bindings).set2.localBinding >= 0;
            for (const instance of buffer.instances) {
                if (!instance.count) continue;
                const localOffset = hasLocal ? this._resolveLocalPoolOffset(instance.owner, instance.descriptorSet) : -1;
                const offsets = lightOffsets ?? buffer.dynamicOffsets;
                this._recordInput(buffer.pass, instance.shader, instance.ia, instance.descriptorSet, bindings, offsets, undefined, localOffset);
            }
        }
    }

    private _recordInput (
        pass: Pass,
        shader: Shader | null,
        ia: InputAssembler,
        local: DescriptorSet | null,
        bindings: WebGPUQueueBindings,
        localOffsets?: readonly number[],
        vertexCount = ia.vertexCount,
        localPoolOffset = -1,
    ): void {
        const draw = this._bridge.extractDrawBindings(ia);
        const { drawInfo: info, indexBuffer, indirectBuffer } = draw;
        if (ia.indirectBuffer && !indirectBuffer) throw new Error('WebGPU indirect buffer is unavailable');
        const topology = this._bindRenderDraw(pass, shader, ia, null, draw, local, bindings, localOffsets, localPoolOffset);
        if (indirectBuffer) {
            const offset = WebGPUDrawRecorder.indirectByteOffset(indirectBuffer, ia);
            if (ia.indexBuffer) this._renderPass.drawIndexedIndirect(indirectBuffer.buffer, offset);
            else this._renderPass.drawIndirect(indirectBuffer.buffer, offset);
            // 实例数量由 GPU 生成，CPU 只记录绘制次数。
            ++this.stats.drawCalls;
            ++this.stats.indirectDrawCalls;
            return;
        }
        const indexed = !!indexBuffer && info.indexCount > 0;
        if (indexed) {
            this._renderPass.drawIndexed(info.indexCount, info.instanceCount, info.firstIndex, info.vertexOffset, info.firstInstance);
        } else {
            this._renderPass.draw(vertexCount, info.instanceCount, info.firstVertex, info.firstInstance);
        }
        this._countDraw(topology, indexed ? info.indexCount : vertexCount, info.instanceCount);
    }

    private _bindRenderDraw (
        pass: Pass,
        shader: Shader | null,
        ia: InputAssembler | null,
        explicitLayouts: readonly WebGPUVertexStreamLayout[] | null,
        draw: WebGPUExtractedDrawBindings,
        local: DescriptorSet | null,
        bindings: WebGPUQueueBindings,
        localOffsets?: readonly number[],
        localPoolOffset = -1,
    ): GPUPrimitiveTopology {
        const layoutInfo = this._getLayoutInfo(pass, bindings);
        const encoder = this._renderPass;
        const entry = this._resolveRenderPipeline(encoder, pass, shader, ia, explicitLayouts, layoutInfo.pipelineLayout, draw.indexFormat);
        if (this._pipeline !== entry.pipeline) {
            encoder.setPipeline(entry.pipeline);
            this._pipeline = entry.pipeline;
        }
        if (entry.hasDepthStencil && this._stencilRef !== entry.stencilRef) {
            encoder.setStencilReference(entry.stencilRef);
            this._stencilRef = entry.stencilRef;
        }
        this._bindDrawGroups(encoder, pass, local, bindings, layoutInfo, localOffsets, localPoolOffset);
        this._bindBuffers(draw, entry.defaultVertexSlot);
        return entry.topology;
    }

    private _resolveRenderPipeline (
        encoder: GPURenderPassEncoder,
        pass: Pass,
        shader: Shader | null,
        ia: InputAssembler | null,
        explicitLayouts: readonly WebGPUVertexStreamLayout[] | null,
        pipelineLayout: GPUPipelineLayout,
        indexFormat: GPUIndexFormat | undefined,
    ): WebGPURenderPipelineEntry {
        const targetKey = this._targetKey;
        const passHash = pass.hash;
        const rs = pass.rasterizerState;
        const { depthBias, depthBiasSlop, depthBiasClamp } = rs;
        const depthBiasEnabled = !!rs.depthBiasEnabled;
        const canUseL1 = typeof passHash === 'number' && shader !== null && ia !== null && explicitLayouts === null;
        const bucket = canUseL1 ? this._pipelineL1ByPass.get(pass) : undefined;
        if (bucket && ia) {
            for (const hit of bucket) {
                if (hit.targetKey === targetKey && hit.passHash === passHash && hit.attrHash === ia.attributesHash && hit.shader === shader
                    && hit.pipelineLayout === pipelineLayout && hit.indexFormat === indexFormat
                    && hit.depthBiasEnabled === depthBiasEnabled && hit.depthBias === depthBias
                    && hit.depthBiasSlop === depthBiasSlop && hit.depthBiasClamp === depthBiasClamp
                    && stridesMatch(hit.strides, ia.vertexBuffers) && attributesMatch(hit.attrs, ia.attributes)) {
                    if (hit.needsBlendColor) {
                        const bc = pass.blendState.blendColor;
                        encoder.setBlendConstant([bc.x, bc.y, bc.z, bc.w]);
                    }
                    return hit.entry;
                }
            }
        }

        const program = shader && this._bridge.extractGraphicsProgram(shader);
        if (!program) throw new Error(`No WebGPU graphics program for ${pass.program}`);
        const { state, blendColor } = this._bridge.extractRenderState(pass, indexFormat);
        const layouts = explicitLayouts ?? this._bridge.extractVertexLayouts(ia!);
        const entry = this._pipelines.getOrCreateRenderPipeline(pipelineLayout, program, state, layouts, this._targetSignature);
        if (blendColor) encoder.setBlendConstant(blendColor);
        if (canUseL1 && shader && ia) {
            const record: L1RenderPipelineEntry = {
                targetKey,
                passHash,
                shader,
                pipelineLayout,
                indexFormat,
                depthBiasEnabled,
                depthBias,
                depthBiasSlop,
                depthBiasClamp,
                attrHash: ia.attributesHash,
                attrs: ia.attributes,
                strides: ia.vertexBuffers.map((buffer) => buffer.stride),
                entry,
                needsBlendColor: blendColor !== null,
            };
            if (!bucket) this._pipelineL1ByPass.set(pass, [record]);
            else bucket.push(record);
        }
        return entry;
    }

    private _getLayoutInfo (pass: Pass, bindings: WebGPUQueueBindings): WebGPUProgramLayoutInfo {
        if (this._lastLayoutInfo !== null && this._lastPhaseID === pass.phaseID
            && this._lastProgram === pass.program && this._lastBindings === bindings) {
            return this._lastLayoutInfo;
        }
        const info = this._bridge.getProgramLayoutInfo(
            pass.phaseID,
            pass.program,
            bindings.storageFormatOverrides,
            bindings.samplingOverrides,
        );
        this._lastPhaseID = pass.phaseID;
        this._lastProgram = pass.program;
        this._lastBindings = bindings;
        this._lastLayoutInfo = info;
        return info;
    }

    private _bindDrawGroups (
        encoder: BindingEncoder,
        pass: Pass,
        local: DescriptorSet | null,
        bindings: WebGPUQueueBindings,
        layoutInfo: WebGPUProgramLayoutInfo,
        localOffsets?: readonly number[],
        localPoolOffset = -1,
    ): void {
        const { passBinding, phaseBinding } = bindings;
        this._bindPassGroup(encoder, 0, passBinding);
        this._bindProgramGroup(encoder, 1, layoutInfo.set1, pass.descriptorSet);
        this._bindProgramGroup(encoder, 2, layoutInfo.set2, local, localOffsets, localPoolOffset);
        this._bindPassGroup(encoder, 3, phaseBinding);
    }

    private _bindPassGroup (encoder: BindingEncoder, index: number, binding: WebGPUPassBindingSnapshot | null): void {
        if (binding) {
            this._bindGroup(encoder, index, binding.bindGroup, binding.dynamicOffsets, binding.dynamicOffsetStart, binding.dynamicOffsetCount);
        } else {
            this._bindGroup(encoder, index, this._bridge.getEmptyBindGroup(), EMPTY_OFFSETS, 0, 0);
        }
    }

    private _bindProgramGroup (
        encoder: BindingEncoder,
        index: number,
        setInfo: WebGPUCompiledSetInfo,
        descriptorSet: DescriptorSet | null,
        offsets?: readonly number[],
        localPoolOffset = -1,
    ): void {
        const localIdx = setInfo.localDynamicSlotIndex;
        const useLocalPool = localPoolOffset >= 0 && localIdx >= 0;
        const group = this._bridge.extractBindGroupForSet(setInfo, descriptorSet, useLocalPool);
        const count = setInfo.dynamicOffsetCount;
        if (this._dynamicOffsets.length < count) this._dynamicOffsets = new Uint32Array(count);
        if (localIdx >= 0) {
            let src = 0;
            for (let i = 0; i < count; ++i) {
                this._dynamicOffsets[i] = i === localIdx ? (useLocalPool ? localPoolOffset : 0) : (offsets?.[src++] ?? 0);
            }
        } else {
            for (let i = 0; i < count; ++i) this._dynamicOffsets[i] = offsets?.[i] ?? 0;
        }
        this._bindGroup(encoder, index, group, this._dynamicOffsets, 0, count);
    }

    private _bindGroup (encoder: BindingEncoder, index: number, group: GPUBindGroup, offsets: Uint32Array, start: number, count: number): void {
        const binding = this._bindGroups[index];
        if (binding.group === group && binding.count === count) {
            let i = 0;
            while (i < count && binding.offsets[i] === offsets[start + i]) ++i;
            if (i === count) return;
        }
        if (count) {
            encoder.setBindGroup(index, group, offsets, start, count);
            if (binding.offsets.length < count) binding.offsets = new Uint32Array(count);
            for (let i = 0; i < count; ++i) binding.offsets[i] = offsets[start + i];
        } else {
            encoder.setBindGroup(index, group);
        }
        binding.group = group;
        binding.count = count;
    }

    private _bindBuffers (draw: WebGPUExtractedDrawBindings, defaultVertexSlot = -1): void {
        const encoder = this._renderPass;
        for (let i = 0; i < draw.vertexBuffers.length; ++i) {
            const buffer = draw.vertexBuffers[i];
            const prev = this._vertexBuffers[i];
            if (buffer?.buffer === prev?.buffer && buffer?.offset === prev?.offset && buffer?.size === prev?.size) continue;
            if (buffer) encoder.setVertexBuffer(i, buffer.buffer, buffer.offset, buffer.size);
            else encoder.setVertexBuffer(i, null);
            this._vertexBuffers[i] = buffer;
        }
        if (defaultVertexSlot >= 0) {
            const fallback = this._bridge.getDefaultVertexBufferSlice();
            const prev = this._vertexBuffers[defaultVertexSlot];
            if (fallback.buffer !== prev?.buffer || fallback.offset !== prev?.offset || fallback.size !== prev?.size) {
                encoder.setVertexBuffer(defaultVertexSlot, fallback.buffer, fallback.offset, fallback.size);
                this._vertexBuffers[defaultVertexSlot] = fallback;
            }
        }
        const { indexBuffer: buffer, indexFormat: format } = draw;
        const prev = this._indexBuffer;
        if (buffer && (buffer.buffer !== prev?.buffer || buffer.offset !== prev.offset || buffer.size !== prev.size || format !== this._indexFormat)) {
            encoder.setIndexBuffer(buffer.buffer, format!, buffer.offset, buffer.size);
            this._indexBuffer = buffer;
            this._indexFormat = format;
        }
    }

    private _countDraw (topology: GPUPrimitiveTopology, count: number, instances: number): void {
        ++this.stats.drawCalls;
        this.stats.instances += instances;
        if (topology === 'triangle-list') this.stats.triangles += Math.floor(count / 3) * instances;
        else if (topology === 'triangle-strip') this.stats.triangles += Math.max(0, count - 2) * instances;
    }
}
