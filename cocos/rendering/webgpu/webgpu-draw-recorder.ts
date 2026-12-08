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
import type { DescriptorSet, InputAssembler, Rect, Shader } from '../../gfx';
import type { Pass } from '../../render-scene/core/pass';
import type { Model } from '../../render-scene/scene/model';
import type { Blit, Dispatch } from '../custom/render-graph';
import { SceneFlags, UpdateFrequency } from '../custom/types';
import type { RenderDrawQueue, RenderInstancingQueue, RenderQueue } from '../custom/web-pipeline-types';
import type { GeometryRenderer } from '../geometry-renderer';
import { batchParticleDraws } from '../particle-instance-stream';
import type { PipelineSceneData } from '../pipeline-scene-data';
import type { WebGPUBuiltinQuads, WebGPUPartialClear } from './webgpu-builtin-quads';
import type { WebGPUTextureSamplingOverrides } from './webgpu-format-utils';
import type { WebGPUBufferSlice, WebGPUPassBindResult } from './webgpu-pass-binding-table';
import type { WebGPUPipelineCache, WebGPURenderTargetSignature, WebGPUVertexStreamLayout } from './webgpu-pipeline-cache';
import type { WebGPUExtractedDrawBindings, WebGPUSceneBridge } from './webgpu-scene-bridge';

export type WebGPUPassBindingSnapshot = Readonly<WebGPUPassBindResult>;

export interface WebGPUFrameDrawStats {
    drawCalls: number;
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
type MaterialFrequency = UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE;
type Scissor = [number, number, number, number];
type Viewport = [...Scissor, number, number];

const NO_LIGHT_OFFSET = 0xFFFFFFFF;
const EMPTY_OFFSETS = new Uint32Array();

export class WebGPUDrawRecorder {
    public readonly stats: WebGPUFrameDrawStats = { drawCalls: 0, instances: 0, triangles: 0 };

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

    constructor (
        private readonly _bridge: WebGPUSceneBridge,
        private readonly _pipelines: WebGPUPipelineCache,
        private readonly _quads: WebGPUBuiltinQuads,
        private readonly _bundleHook?: WebGPUBundleHook,
    ) {}

    public static snapshotBinding (result: WebGPUPassBindResult | null): WebGPUPassBindingSnapshot | null {
        return result && { ...result };
    }

    public beginRenderPass (pass: GPURenderPassEncoder, targetSignature: WebGPURenderTargetSignature): void {
        this._renderPass = pass;
        this._targetSignature = targetSignature;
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
    }

    public resetFrameStats (): void {
        this.stats.drawCalls = this.stats.instances = this.stats.triangles = 0;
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
            for (let i = 0; i < batch.shaders.length; ++i) {
                const pass = batch.passes[i];
                if (pass.phaseID === phaseID) this._recordInput(pass, batch.shaders[i], batch.inputAssembler, batch.descriptorSet, bindings);
            }
        }
    }

    public recordBlit (blit: Blit, bindings: WebGPUQueueBindings, local: DescriptorSet | null = null): void {
        const pass = blit.material!.passes[blit.passID];
        pass.update();
        const draw = this._quads.fullscreenBindings;
        const topology = this._bindRenderDraw(pass, pass.getShaderVariant(), this._quads.fullscreenVertexLayouts, draw, local, bindings);
        this._quads.drawBlit(this._renderPass);
        this._countDraw(topology, draw.drawInfo.indexCount, 1);
    }

    public recordModels (models: readonly Model[], bindings: WebGPUQueueBindings): void {
        for (const model of models) {
            for (const subModel of model.subModels) {
                for (let i = 0; i < subModel.passes.length; ++i) {
                    this._recordInput(subModel.passes[i], subModel.shaders[i], subModel.inputAssembler, subModel.descriptorSet, bindings);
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
        this.setViewport(0, 0, area.width, area.height);
        this.setScissorRect(area.x, area.y, area.width, area.height);
        this._recordInput(subModel.passes[0], subModel.shaders[0], subModel.inputAssembler, subModel.descriptorSet, bindings);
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
        pass.update();
        const shader = pass.getShaderVariant();
        const program = shader && this._bridge.extractComputeProgram(shader);
        if (!program) throw new Error(`No WebGPU compute program for ${pass.program}`);
        const { pipeline } = this._pipelines.getOrCreateComputePipeline(this._getLayout(pass, bindings), program);
        const encoder = this._computePass;
        if (this._pipeline !== pipeline) {
            encoder.setPipeline(pipeline);
            this._pipeline = pipeline;
        }
        this._bindDrawGroups(encoder, pass, null, bindings);
        encoder.dispatchWorkgroups(item.threadGroupCountX, item.threadGroupCountY, item.threadGroupCountZ);
    }

    private _recordDrawQueue (queue: RenderDrawQueue, bindings: WebGPUQueueBindings, lightOffsets?: readonly number[]): void {
        const { instances } = queue;
        for (let i = 0; i < instances.length; ++i) {
            const { subModel, passIndex } = instances[i];
            const model = subModel!;
            const pass = model.passes[passIndex];
            const batch = lightOffsets ? null : batchParticleDraws(pass.device, instances, i, instances.length);
            if (batch) i = batch.last;
            this._recordInput(pass, model.shaders[passIndex], batch?.ia ?? model.inputAssembler, model.descriptorSet, bindings, lightOffsets);
        }
    }

    private _recordInstancingQueue (queue: RenderInstancingQueue, bindings: WebGPUQueueBindings, lightOffsets?: readonly number[]): void {
        for (const buffer of queue.instanceBuffers) {
            if (!buffer.hasPendingModels) continue;
            for (const instance of buffer.instances) {
                if (!instance.count) continue;
                this._recordInput(buffer.pass, instance.shader, instance.ia, instance.descriptorSet, bindings,
                    lightOffsets ?? buffer.dynamicOffsets);
            }
        }
    }

    private _recordInput (
        pass: Pass, shader: Shader | null, ia: InputAssembler, local: DescriptorSet | null,
        bindings: WebGPUQueueBindings, localOffsets?: readonly number[], vertexCount = ia.vertexCount,
    ): void {
        const draw = this._bridge.extractDrawBindings(ia);
        if (draw.indirectBuffer) throw new Error('WebGPU draw recorder requires direct draw arguments');
        const { drawInfo: info, indexBuffer } = draw;
        const indexed = !!indexBuffer && info.indexCount > 0;
        const topology = this._bindRenderDraw(pass, shader, this._bridge.extractVertexLayouts(ia), draw, local, bindings, localOffsets);
        if (indexed) {
            this._renderPass.drawIndexed(info.indexCount, info.instanceCount, info.firstIndex, info.vertexOffset, info.firstInstance);
        } else {
            this._renderPass.draw(vertexCount, info.instanceCount, info.firstVertex, info.firstInstance);
        }
        this._countDraw(topology, indexed ? info.indexCount : vertexCount, info.instanceCount);
    }

    private _bindRenderDraw (
        pass: Pass, shader: Shader | null, layouts: readonly WebGPUVertexStreamLayout[], draw: WebGPUExtractedDrawBindings,
        local: DescriptorSet | null, bindings: WebGPUQueueBindings, localOffsets?: readonly number[],
    ): GPUPrimitiveTopology {
        const program = shader && this._bridge.extractGraphicsProgram(shader);
        if (!program) throw new Error(`No WebGPU graphics program for ${pass.program}`);
        const { state, blendColor } = this._bridge.extractRenderState(pass, draw.indexFormat);
        const entry = this._pipelines.getOrCreateRenderPipeline(this._getLayout(pass, bindings), program, state, layouts, this._targetSignature);
        const encoder = this._renderPass;
        if (this._pipeline !== entry.pipeline) {
            encoder.setPipeline(entry.pipeline);
            this._pipeline = entry.pipeline;
        }
        if (entry.hasDepthStencil && this._stencilRef !== entry.stencilRef) {
            encoder.setStencilReference(entry.stencilRef);
            this._stencilRef = entry.stencilRef;
        }
        if (blendColor) encoder.setBlendConstant(blendColor);
        this._bindDrawGroups(encoder, pass, local, bindings, localOffsets);
        this._bindBuffers(draw);
        return entry.topology;
    }

    private _getLayout (pass: Pass, bindings: WebGPUQueueBindings): GPUPipelineLayout {
        return this._bridge.getPipelineLayout(pass.phaseID, pass.program, bindings.storageFormatOverrides, bindings.samplingOverrides);
    }

    private _bindDrawGroups (
        encoder: BindingEncoder, pass: Pass, local: DescriptorSet | null, bindings: WebGPUQueueBindings, localOffsets?: readonly number[],
    ): void {
        const { passBinding, phaseBinding } = bindings;
        this._bindPassGroup(encoder, 0, passBinding);
        this._bindProgramGroup(encoder, 1, pass, UpdateFrequency.PER_BATCH, pass.descriptorSet, bindings);
        this._bindProgramGroup(encoder, 2, pass, UpdateFrequency.PER_INSTANCE, local, bindings, localOffsets);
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
        encoder: BindingEncoder, index: number, pass: Pass, frequency: MaterialFrequency,
        descriptorSet: DescriptorSet | null, bindings: WebGPUQueueBindings, offsets?: readonly number[],
    ): void {
        const { phaseID, program } = pass;
        const { storageFormatOverrides } = bindings;
        const sampling = bindings.samplingOverrides?.get(frequency);
        const group = this._bridge.extractBindGroup(phaseID, program, frequency, descriptorSet, storageFormatOverrides, sampling);
        const count = this._bridge.getProgramDynamicOffsetCount(phaseID, program, frequency, storageFormatOverrides, sampling);
        if (this._dynamicOffsets.length < count) this._dynamicOffsets = new Uint32Array(count);
        for (let i = 0; i < count; ++i) this._dynamicOffsets[i] = offsets?.[i] ?? 0;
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

    private _bindBuffers (draw: WebGPUExtractedDrawBindings): void {
        const encoder = this._renderPass;
        for (let i = 0; i < draw.vertexBuffers.length; ++i) {
            const buffer = draw.vertexBuffers[i];
            const prev = this._vertexBuffers[i];
            if (buffer?.buffer === prev?.buffer && buffer?.offset === prev?.offset && buffer?.size === prev?.size) continue;
            if (buffer) encoder.setVertexBuffer(i, buffer.buffer, buffer.offset, buffer.size);
            else encoder.setVertexBuffer(i, null);
            this._vertexBuffers[i] = buffer;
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
