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
import { ClearFlagBit, ComparisonFunc, Format, LoadOp, Rect, StoreOp } from '../../gfx';
import type { Buffer, Device, Texture, Viewport } from '../../gfx';
import type { WebGPUDevice } from '../../gfx/webgpu/webgpu-device';
import { ShadowType } from '../../render-scene/scene';
import { PipelineSceneData } from '../pipeline-scene-data';
import { WebGPUBuiltinQuads } from '../webgpu/webgpu-builtin-quads';
import { WebGPUDrawRecorder } from '../webgpu/webgpu-draw-recorder';
import type { WebGPUQueueBindings } from '../webgpu/webgpu-draw-recorder';
import { gfxFormatToGPUTextureFormat, hasStencilFormat } from '../webgpu/webgpu-format-utils';
import type { WebGPUTextureSampling } from '../webgpu/webgpu-format-utils';
import { WebGPULocalUniformPool } from '../webgpu/webgpu-local-uniform-pool';
import { WebGPUPassBindingTable } from '../webgpu/webgpu-pass-binding-table';
import { WebGPUPipelineCache } from '../webgpu/webgpu-pipeline-cache';
import { composeTextureViewOptions, WebGPUResourceTable } from '../webgpu/webgpu-resource-table';
import type {
    WebGPUColorAttachmentDesc,
    WebGPUDepthStencilAttachmentDesc,
    WebGPUTextureViewOptions,
} from '../webgpu/webgpu-resource-table';
import { WebGPUSceneBridge } from '../webgpu/webgpu-scene-bridge';
import { getRenderArea } from './define';
import { DescriptorTypeOrder } from './layout-graph';
import type { LayoutGraphData } from './layout-graph';
import type {
    ComputePass, ComputeView, CopyPass, MovePass, RasterPass, RasterView, RenderData, RenderGraph, ResolvePass, ResourceGraph, SceneData,
} from './render-graph';
import { BlitType, RenderGraphValue, ResourceGraphValue } from './render-graph';
import { LightResource, SceneCulling } from './scene-culling';
import { AccessType, AttachmentType, ResolveFlags, ResourceDimension, ResourceFlags, ResourceResidency, SceneFlags, UpdateFrequency } from './types';
import type { CopyPair, MovePair, ResolvePair, UploadPair } from './types';
import type { RenderQueue } from './web-pipeline-types';
import type { WebGPUPipeline } from './webgpu-pipeline';

const INVALID_ID = 0xFFFFFFFF;
const EMPTY_BINDINGS: WebGPUQueueBindings = { passBinding: null, phaseBinding: null };

function isResourceView (graph: ResourceGraph, id: number): boolean {
    return graph.h(ResourceGraphValue.FormatView, id) || graph.h(ResourceGraphValue.SubresourceView, id);
}

function resourceRoot (graph: ResourceGraph, id: number): number {
    while (id !== INVALID_ID && isResourceView(graph, id)) id = graph.getParent(id);
    return id;
}

function isTransient (residency: ResourceResidency): boolean {
    return residency === ResourceResidency.MANAGED || residency === ResourceResidency.MEMORYLESS;
}

function hasViewport (viewport: Readonly<Viewport>): boolean {
    return viewport.width > 0 && viewport.height > 0;
}

function isPartialViewport (viewport: Readonly<Viewport>, width: number, height: number): boolean {
    return hasViewport(viewport) && (viewport.left !== 0 || viewport.top !== 0 || viewport.width < width || viewport.height < height);
}

function attachmentAspects (format: Format, view: RasterView): ClearFlagBit {
    if (view.attachmentType !== AttachmentType.DEPTH_STENCIL) return ClearFlagBit.COLOR;
    const nativeFormat = gfxFormatToGPUTextureFormat(format);
    if (nativeFormat === 'stencil8') return ClearFlagBit.STENCIL;
    return nativeFormat && hasStencilFormat(nativeFormat) ? ClearFlagBit.DEPTH_STENCIL : ClearFlagBit.DEPTH;
}

function findDescriptorBinding (set: { bindingMap: Map<number, number>; descriptorBlocks: { offset: number; descriptors: { descriptorID: number }[] }[] }, descriptorID: number): number {
    const mapped = set.bindingMap.get(descriptorID);
    if (mapped !== undefined) return mapped;
    for (const block of set.descriptorBlocks) {
        for (let i = 0; i < block.descriptors.length; ++i) {
            if (block.descriptors[i].descriptorID === descriptorID) return block.offset + i;
        }
    }
    return -1;
}

function bindingFlags (layout: LayoutGraphData | undefined, layoutID: number, name: string): ResourceFlags {
    if (!layout || layoutID === INVALID_ID) return ResourceFlags.NONE;
    const id = layout.attributeIndex.get(name);
    if (id === undefined) return ResourceFlags.NONE;
    for (const freq of [UpdateFrequency.PER_PASS, UpdateFrequency.PER_PHASE]) {
        const set = layout.getLayout(layoutID).getSet(freq)?.descriptorSetLayoutData;
        if (!set) continue;
        if (set.uniformBlocks.has(id)) return ResourceFlags.UNIFORM;
        for (const block of set.descriptorBlocks) {
            if (!block.descriptors.some((desc) => desc.descriptorID === id)) continue;
            switch (block.type) {
            case DescriptorTypeOrder.STORAGE_BUFFER:
            case DescriptorTypeOrder.DYNAMIC_STORAGE_BUFFER:
            case DescriptorTypeOrder.STORAGE_IMAGE: return ResourceFlags.STORAGE;
            default: return ResourceFlags.SAMPLED;
            }
        }
    }
    return ResourceFlags.NONE;
}

function passLayout (layout: LayoutGraphData, rg: RenderGraph, id: number, parent = layout.N): number {
    const name = rg.getLayout(id);
    return name ? layout.locateChild(parent, name) : parent;
}

function queuePhase (layout: LayoutGraphData, rg: RenderGraph, id: number, stage: number): number {
    const { phaseID } = rg.value(RenderGraphValue.Queue, id);
    if (phaseID !== INVALID_ID) return phaseID;
    const name = rg.getLayout(id);
    if (name && stage !== INVALID_ID) return layout.locateChild(stage, name);
    for (const edge of rg.children(id)) {
        const child = rg.child(edge);
        if (rg.h(RenderGraphValue.Blit, child)) {
            const blit = rg.value(RenderGraphValue.Blit, child);
            if (blit.blitType === BlitType.FULLSCREEN_QUAD) return blit.material!.passes[blit.passID].phaseID;
        }
    }
    return INVALID_ID;
}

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

function hasPassHazard (graph: ResourceGraph, a: RasterPass, b: RasterPass): boolean {
    for (const [name, av] of a.rasterViews) {
        if (av.accessType !== AccessType.READ && hasResourceAlias(graph, b.computeViews, name)) return true;
    }
    for (const [name, bv] of b.rasterViews) {
        if (bv.accessType !== AccessType.READ && hasResourceAlias(graph, a.computeViews, name)) return true;
    }
    for (const [name, aViews] of a.computeViews) {
        for (const [other, bViews] of b.computeViews) {
            if (sameResource(graph, name, other) && (aViews.some((v) => v.accessType !== AccessType.READ)
                || bViews.some((v) => v.accessType !== AccessType.READ))) return true;
        }
    }
    return false;
}

function sameResource (graph: ResourceGraph, name: string, other: string): boolean {
    const id = resourceRoot(graph, graph.find(name));
    return name === other || (id !== INVALID_ID && id === resourceRoot(graph, graph.find(other)));
}

function hasResourceAlias (graph: ResourceGraph, views: Map<string, ComputeView[]>, name: string): boolean {
    for (const other of views.keys()) if (sameResource(graph, name, other)) return true;
    return false;
}

function canMergeRasterPasses (prev: RasterPass, curr: RasterPass): boolean {
    if (prev.count !== curr.count || prev.quality !== curr.quality
        || !prev.rasterViews.size || prev.rasterViews.size !== curr.rasterViews.size
        || !viewportEquals(prev.viewport, curr.viewport)
        || prev.subpassGraph.nv() || curr.subpassGraph.nv()) {
        return false;
    }
    const it = prev.rasterViews.entries();
    for (const [name, cv] of curr.rasterViews) {
        const [pn, pv] = it.next().value as [string, RasterView];
        if (pn !== name || cv.attachmentType !== pv.attachmentType || cv.accessType !== pv.accessType
            || cv.loadOp !== LoadOp.LOAD || pv.storeOp !== StoreOp.STORE) {
            return false;
        }
    }
    return true;
}

export interface ISceneCullingProvider {
    enableLightCulling: boolean;
    buildRenderQueues (rg: RenderGraph, layout: LayoutGraphData, sceneData: PipelineSceneData): void;
    clear (): void;
}

interface WebGPUExecutorInit {
    readonly resourceGraph: ResourceGraph;
    readonly layoutGraph: LayoutGraphData;
    readonly bridge: WebGPUSceneBridge;
    readonly culling?: ISceneCullingProvider;
    readonly resolveRenderQueue?: (id: number, scene: SceneData) => RenderQueue | undefined;
}

const GPU_TEX_COPY_SRC = 0x01;
const GPU_TEX_COPY_DST = 0x02;
const GPU_TEX_TEXTURE_BINDING = 0x04;
const GPU_TEX_STORAGE_BINDING = 0x08;
const GPU_TEX_RENDER_ATTACHMENT = 0x10;
const GPU_BUF_COPY_SRC = 0x0004;
const GPU_BUF_COPY_DST = 0x0008;
const GPU_BUF_UNIFORM = 0x0040;
const GPU_BUF_STORAGE = 0x0080;
const GPU_BUF_INDIRECT = 0x0100;

function textureUsage (flags: ResourceFlags): GPUTextureUsageFlags {
    let usage = 0;
    if (flags & ResourceFlags.TRANSFER_SRC) usage |= GPU_TEX_COPY_SRC;
    if (flags & ResourceFlags.TRANSFER_DST) usage |= GPU_TEX_COPY_DST;
    if (flags & (ResourceFlags.SAMPLED | ResourceFlags.INPUT_ATTACHMENT)) usage |= GPU_TEX_TEXTURE_BINDING;
    if (flags & ResourceFlags.STORAGE) usage |= GPU_TEX_STORAGE_BINDING;
    if (flags & (ResourceFlags.COLOR_ATTACHMENT | ResourceFlags.DEPTH_STENCIL_ATTACHMENT)) usage |= GPU_TEX_RENDER_ATTACHMENT;
    return usage;
}

function bufferUsage (flags: ResourceFlags): GPUBufferUsageFlags {
    let usage = 0;
    if (flags & ResourceFlags.TRANSFER_SRC) usage |= GPU_BUF_COPY_SRC;
    if (flags & ResourceFlags.TRANSFER_DST) usage |= GPU_BUF_COPY_DST;
    if (flags & ResourceFlags.UNIFORM) usage |= GPU_BUF_UNIFORM;
    if (flags & ResourceFlags.STORAGE) usage |= GPU_BUF_STORAGE;
    if (flags & ResourceFlags.INDIRECT) usage |= GPU_BUF_INDIRECT;
    return usage;
}

function textureFormat (format: Format): GPUTextureFormat {
    const mapped = gfxFormatToGPUTextureFormat(format);
    if (!mapped) throw new Error(`Unsupported WebGPU resource format ${Format[format]}`);
    return mapped;
}

export class WebGPUExecutor {
    public readonly plan: WebGPUGraphCompilerPlan;
    public readonly bridge: WebGPUSceneBridge;
    public readonly resourceTable: WebGPUResourceTable;
    public readonly pipelineCache: WebGPUPipelineCache;
    public readonly passBindingTable: WebGPUPassBindingTable;
    public readonly localUniformPool: WebGPULocalUniformPool;
    public readonly builtinQuads: WebGPUBuiltinQuads;
    public readonly recorder: WebGPUDrawRecorder;
    public readonly culling: ISceneCullingProvider;

    private readonly _pipeline: WebGPUPipeline | null;
    private readonly _resources: ResourceGraph;
    private readonly _layout: LayoutGraphData;
    private readonly _sceneData: PipelineSceneData;
    private readonly _resolveRenderQueue: NonNullable<WebGPUExecutorInit['resolveRenderQueue']>;
    private readonly _lightResource = new LightResource();
    private _lightBuffer: Buffer | null = null;
    private readonly _viewOptions = new Map<string, WebGPUTextureViewOptions>();
    private readonly _viewRoots = new Map<string, string>();
    private readonly _transientTextures = new Set<number>();
    private readonly _bindings: WebGPUQueueBindings[] = [];
    private readonly _sceneQueues = new Map<number, RenderQueue>();
    private readonly _uploads = new Map<UploadPair, { buffer: GPUBuffer; size: number }>();
    private readonly _transientResources: { destroy (): void }[] = [];

    constructor (init: WebGPUExecutorInit | WebGPUPipeline) {
        this._resources = init.resourceGraph;
        this._layout = init.layoutGraph;
        this.plan = new WebGPUGraphCompilerPlan(this._layout);
        this._pipeline = 'bridge' in init ? null : init;
        this._sceneData = this._pipeline?.pipelineSceneData ?? new PipelineSceneData();
        this.culling = ('bridge' in init && init.culling) || new SceneCulling();
        this._resolveRenderQueue = ('bridge' in init && init.resolveRenderQueue) || ((id): RenderQueue | undefined => {
            const culling = this.culling;
            if (culling instanceof SceneCulling) {
                const query = culling.renderQueueQueryIndex.get(id);
                if (query) return culling.renderQueues[query.renderQueueTarget];
            }
            return undefined;
        });
        this.bridge = 'bridge' in init ? init.bridge : WebGPUSceneBridge.fromGfxDevice(init.device, this._layout, this._resources);
        this.resourceTable = new WebGPUResourceTable(this.bridge);
        this.pipelineCache = new WebGPUPipelineCache(this.bridge);
        this.passBindingTable = new WebGPUPassBindingTable(this.bridge, this._layout);
        this.localUniformPool = new WebGPULocalUniformPool(this.bridge.device);
        this.builtinQuads = new WebGPUBuiltinQuads(this.bridge.device);
        this.recorder = new WebGPUDrawRecorder(this.bridge, this.pipelineCache, this.builtinQuads);
        this.bridge.attachResourceTable(this.resourceTable);
        this.bridge.attachLocalUniformPool(this.localUniformPool);
        if (this._pipeline) {
            (this._pipeline.device as WebGPUDevice).setLocalUBODeferred(this._pipeline, true);
        }
        const getTexture = this.resourceTable.getTexture.bind(this.resourceTable);
        this.resourceTable.getTexture = (name): GPUTexture | null => getTexture(this._viewRoots.get(name) ?? name);
        this.bridge.getTextureViewByName = (name, options): GPUTextureView | null => {
            const alias = this._viewOptions.get(name);
            const composed = composeTextureViewOptions(alias, options);
            return this.resourceTable.getTextureViewByName(name, composed && options?.role === 'storage'
                ? { ...composed, mipLevelCount: 1 } : composed);
        };
        const evict = (_object: GPUTexture | GPUTextureView | GPUBuffer, uid: number): void => {
            this.passBindingTable.onResourceEvict(uid);
            this.bridge.onResourceEvict(uid);
        };
        this.resourceTable.onTextureEvict = this.resourceTable.onViewEvict = this.resourceTable.onBufferEvict = evict;
    }

    public execute (rg: RenderGraph): void {
        const { plan, resourceTable, passBindingTable, localUniformPool, builtinQuads, recorder, bridge, pipelineCache } = this;
        plan.compile(rg, this._resources);
        resourceTable.beginFrame();
        passBindingTable.beginFrame(resourceTable.serial);
        localUniformPool.beginFrame(resourceTable.serial);
        builtinQuads.beginFrame();
        recorder.resetFrameStats();
        bridge.beginFrame(resourceTable.serial);
        pipelineCache.beginFrame(resourceTable.serial);
        this._syncResources();

        this._prepare(rg);

        const { device } = bridge;
        const gfxDevice = this._pipeline?.device as { beginCommandRecording?: () => void; endCommandRecording?: () => void } | undefined;
        gfxDevice?.beginCommandRecording?.();
        try {
            const encoder = device.createCommandEncoder();
            this._encode(rg, encoder);
            device.queue.submit([encoder.finish()]);
        } finally {
            gfxDevice?.endCommandRecording?.();
            this._destroyTransientResources();
        }

        this._writeStats();
        resourceTable.endFrameSweep();
        passBindingTable.endFrameSweep();
        localUniformPool.endFrameSweep();
        pipelineCache.sweepIdle(300);
        bridge.endFrameSweep();
    }

    public invalidateExternalTexture (name: string, texture: Texture | GPUTexture): void {
        const native = this.bridge.unwrapTexture(texture);
        if (native) this.resourceTable.invalidateExternalTexture(name, native);
    }

    public unbindExternalTexture (name: string, texture?: Texture | GPUTexture): void {
        this.bridge.unbindExternalTexture(name, texture);
    }

    public removePersistentResource (name: string): void {
        this.resourceTable.removePersistentTexture(name);
        this.resourceTable.removePersistentBuffer(name);
    }

    public flushUnused (): void {
        this.resourceTable.flushUnused();
        this.passBindingTable.flushUnused();
        this.pipelineCache.sweepIdle(0);
    }

    public release (): void {
        this._destroyTransientResources();
        this.culling.clear();
        this._sceneQueues.clear();
        this._bindings.length = 0;
        this._viewOptions.clear();
        this._viewRoots.clear();
        this._transientTextures.clear();
        this._lightResource.clear();
        this._lightBuffer?.destroy();
        this._lightBuffer = null;
        this.resourceTable.release();
        this.passBindingTable.release();
        this.localUniformPool.release();
        this.pipelineCache.release();
        this.recorder.clearPipelineL1Cache();
        this.builtinQuads.destroy();
        this.bridge.release();
        if (this._pipeline) {
            (this._pipeline.device as WebGPUDevice).setLocalUBODeferred(this._pipeline, false);
        }
    }

    public destroy (): void {
        this.release();
    }

    private _destroyTransientResources (): void {
        for (const resource of this._transientResources) resource.destroy();
        this._transientResources.length = 0;
        for (const { buffer } of this._uploads.values()) buffer.destroy();
        this._uploads.clear();
    }

    private _syncResources (): void {
        const { _resources: graph, _viewOptions: viewOptions, plan, resourceTable: table, bridge } = this;
        const roots: number[] = [];
        const views: number[] = [];
        const viewFormats = new Map<number, Set<GPUTextureFormat>>();
        viewOptions.clear();
        this._viewRoots.clear();
        this._transientTextures.clear();
        for (const id of graph.v()) {
            if (plan.resFirstUse[id] < 0) continue;
            const kind = graph.w(id);
            if (kind !== ResourceGraphValue.FormatView && kind !== ResourceGraphValue.SubresourceView) {
                roots.push(id);
                continue;
            }
            views.push(id);
            const root = resourceRoot(graph, id);
            const { format } = graph.value(kind, id);
            if (format !== Format.UNKNOWN && format !== graph.getDesc(root).format) {
                let formats = viewFormats.get(root);
                if (!formats) viewFormats.set(root, formats = new Set());
                formats.add(textureFormat(format));
            }
        }

        roots.sort((a, b) => plan.resFirstUse[a] - plan.resFirstUse[b]);
        for (const id of roots) {
            const name = graph.getName(id);
            const desc = graph.getDesc(id);
            const kind = graph.w(id);
            if (kind === ResourceGraphValue.Swapchain) {
                const { swapchain, renderWindow, isDepthStencil } = graph.value(kind, id);
                if (swapchain) {
                    if (isDepthStencil) bridge.importSwapchainDepth(name, swapchain);
                    else bridge.importSwapchainColor(name);
                } else {
                    const framebuffer = renderWindow!.framebuffer;
                    bridge.importExternalTexture(name, isDepthStencil ? framebuffer.depthStencilTexture! : framebuffer.colorTextures[0]!);
                    const extView = table.getExternalTextureViewOptions(name);
                    if (extView) viewOptions.set(name, extView);
                }
                continue;
            }
            if (kind === ResourceGraphValue.Framebuffer) {
                const framebuffer = graph.value(kind, id);
                const flag = ResourceFlags.DEPTH_STENCIL_ATTACHMENT;
                const texture = (desc.flags | plan.resUsedFlags[id]) & flag ? framebuffer.depthStencilTexture : framebuffer.colorTextures[0];
                bridge.importExternalTexture(name, texture!);
                const extView = table.getExternalTextureViewOptions(name);
                if (extView) viewOptions.set(name, extView);
                continue;
            }

            const flags = desc.flags | plan.resUsedFlags[id];
            const transient = isTransient(graph.getTraits(id).residency);
            const first = plan.resFirstUse[id];
            const last = plan.resLastUse[id];
            if (kind === ResourceGraphValue.ManagedBuffer || kind === ResourceGraphValue.PersistentBuffer || desc.dimension === ResourceDimension.BUFFER) {
                const gfxBuffer = kind === ResourceGraphValue.ManagedBuffer || kind === ResourceGraphValue.PersistentBuffer
                    ? graph.value(kind, id).buffer : null;
                if (gfxBuffer) {
                    const slice = bridge.unwrapBufferSlice(gfxBuffer)!;
                    table.importBuffer(name, slice.buffer, slice.offset, slice.size);
                } else {
                    const buffer = { label: name, size: desc.width, usage: bufferUsage(flags) };
                    if (transient) table.acquireTransientBuffer(name, buffer, first, last);
                    else table.acquirePersistentBuffer(name, buffer);
                }
            } else {
                const gfxTexture = kind === ResourceGraphValue.ManagedTexture || kind === ResourceGraphValue.PersistentTexture
                    ? graph.value(kind, id).texture : null;
                if (gfxTexture) {
                    bridge.importExternalTexture(name, gfxTexture);
                    const extView = table.getExternalTextureViewOptions(name);
                    if (extView) viewOptions.set(name, extView);
                } else {
                    const dimension = desc.dimension === ResourceDimension.TEXTURE3D ? '3d' : desc.dimension === ResourceDimension.TEXTURE1D ? '1d' : '2d';
                    const texture = {
                        label: name, width: desc.width, height: desc.height, depthOrArrayLayers: desc.depthOrArraySize,
                        dimension, format: textureFormat(desc.format), mipLevelCount: desc.mipLevels, sampleCount: desc.sampleCount,
                        usage: textureUsage(flags), viewFormats: Array.from(viewFormats.get(id) ?? []),
                    } as const;
                    if (transient) {
                        table.acquireTransientTexture(name, texture, first, last);
                        this._transientTextures.add(id);
                    } else table.acquirePersistentTexture(name, texture);
                }
            }
        }

        for (const id of views) {
            const name = graph.getName(id);
            const parent = graph.getName(graph.getParent(id));
            const inherited = viewOptions.get(parent);
            let subOptions: WebGPUTextureViewOptions;
            if (graph.h(ResourceGraphValue.FormatView, id)) {
                const { format } = graph.value(ResourceGraphValue.FormatView, id);
                subOptions = { format: textureFormat(format) };
            } else {
                const view = graph.value(ResourceGraphValue.SubresourceView, id);
                subOptions = {
                    format: view.format === Format.UNKNOWN ? undefined : textureFormat(view.format),
                    baseMipLevel: view.indexOrFirstMipLevel,
                    mipLevelCount: view.numMipLevels || undefined,
                    baseArrayLayer: view.firstArraySlice,
                    arrayLayerCount: view.numArraySlices || undefined,
                    plane: view.numPlanes ? view.firstPlane : undefined,
                };
            }
            const composed = composeTextureViewOptions(inherited, subOptions);
            if (composed) viewOptions.set(name, composed);
            this._viewRoots.set(name, this._viewRoots.get(parent) ?? parent);
        }
    }

    private _prepare (rg: RenderGraph): void {
        const { culling, _sceneData: sceneData, _lightResource: lights, plan } = this;
        culling.clear();
        lights.clear();
        culling.buildRenderQueues(rg, this._layout, sceneData);
        if (culling instanceof SceneCulling && culling.lightBoundsCullings.size) {
            lights.buildLights(culling, sceneData.isHDR, sceneData.shadows);
            const updateBuffer = (buffer: Buffer, data: Float32Array, count: number): void => {
                this._lightBuffer = buffer;
                const slice = this.bridge.unwrapBufferSlice(buffer)!;
                this.bridge.device.queue.writeBuffer(slice.buffer, slice.offset, data, 0, count);
            };
            lights.buildLightBuffer({ updateBuffer } as Parameters<LightResource['buildLightBuffer']>[0]);
            lights.tryUpdateRenderSceneLocalDescriptorSet(culling);
        }

        this._bindings.length = rg.nv();
        this._sceneQueues.clear();
        for (let i = 0; i < plan.topPassCount; ++i) {
            if (!plan.alivePasses[i]) continue;
            const id = plan.topPassVerts[i];
            const kind = rg.w(id);
            if (kind === RenderGraphValue.RasterPass || kind === RenderGraphValue.Compute) {
                const pass = rg.value(kind, id);
                const layout = passLayout(this._layout, rg, id);
                const data = [rg.globalRenderData, rg.getData(id)];
                this._prepareBindings(rg, id, layout, INVALID_ID, pass.computeViews, data, data.length);
            }
        }
        this.passBindingTable.flushUniforms();

        const uploaded = new Set<RenderQueue>();
        for (const queue of this._sceneQueues.values()) {
            if (uploaded.has(queue)) continue;
            uploaded.add(queue);
            for (const drawQueue of [queue.opaqueQueue, queue.transparentQueue]) {
                const { instances } = drawQueue;
                for (let i = 0; i < instances.length; ++i) {
                    const owner = instances[i].subModel?.owner;
                    if (owner) this.localUniformPool.syncModel(owner);
                }
            }
            for (const instancing of [queue.opaqueInstancingQueue, queue.transparentInstancingQueue]) {
                for (const batch of instancing.instanceBuffers) {
                    if (!batch.hasPendingModels) continue;
                    for (const instance of batch.instances) {
                        if (!instance.count) continue;
                        instance.ia.instanceCount = instance.count;
                        const slice = this.bridge.unwrapBufferSlice(instance.vb)!;
                        this.bridge.device.queue.writeBuffer(slice.buffer, slice.offset, instance.data.buffer as ArrayBuffer,
                            instance.data.byteOffset, instance.count * instance.stride);
                    }
                }
            }
        }
        const profiler = this._pipeline?.profiler;
        if (profiler?.enabled) this.localUniformPool.syncModel(profiler);
        this.localUniformPool.flush();
        for (let i = 0; i < plan.topPassCount; ++i) {
            const id = plan.topPassVerts[i];
            if (!plan.alivePasses[i] || !rg.h(RenderGraphValue.Copy, id)) continue;
            for (const pair of rg.value(RenderGraphValue.Copy, id).uploadPairs) {
                if (!pair.source.byteLength || this._uploads.has(pair)) continue;
                const size = pair.source.byteLength;
                const targetSlice = this.resourceTable.getBufferSlice(pair.target);
                if (!targetSlice || size > targetSlice.size || size % 4 || targetSlice.offset % 4) {
                    throw new Error(`Invalid WebGPU buffer upload to "${pair.target}"`);
                }
                const { device } = this.bridge;
                const buffer = device.createBuffer({ size, usage: GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST });
                device.queue.writeBuffer(buffer, 0, pair.source);
                this._uploads.set(pair, { buffer, size });
            }
        }
    }

    private _prepareBindings (
        rg: RenderGraph, id: number, stage: number, phase: number, views: Map<string, ComputeView[]>, data: RenderData[], passDataCount: number,
    ): void {
        const { _layout: layout, _resources: resources, passBindingTable: table } = this;
        const storage = new Map<number, GPUTextureFormat>();
        const sampling = new Map<UpdateFrequency, Map<number, WebGPUTextureSampling>>();
        const prepare = (layoutID: number, frequency: UpdateFrequency): WebGPUQueueBindings['passBinding'] => {
            if (layoutID === INVALID_ID) return null;
            const set = layout.getLayout(layoutID).getSet(frequency)?.descriptorSetLayoutData;
            if (!set) return null;
            const overrides = new Map<number, WebGPUTextureSampling>();
            const applyDataTextures = (from: number, to: number): void => {
                for (let i = from; i < to; ++i) {
                    const item = data[i];
                    for (const [descriptorID, tex] of item.textures) {
                        if (findDescriptorBinding(set, descriptorID) < 0) continue;
                        const native = this.bridge.unwrapTexture(tex);
                        const format = native?.format ?? gfxFormatToGPUTextureFormat(tex.format);
                        if (!format) continue;
                        let compare = ComparisonFunc.ALWAYS;
                        for (const d of data) compare = d.samplers.get(descriptorID)?.info.cmpFunc ?? compare;
                        overrides.set(descriptorID, { format, comparison: compare !== ComparisonFunc.ALWAYS });
                    }
                }
            };
            const passEnd = Math.min(passDataCount, data.length);
            applyDataTextures(0, passEnd);
            for (const [name, bindings] of views) {
                const texture = this.resourceTable.getTexture(name);
                if (!texture) continue;
                const format = this._viewOptions.get(name)?.format ?? texture.format;
                for (const binding of bindings) {
                    const descriptorID = layout.attributeIndex.get(binding.name);
                    if (descriptorID === undefined) continue;
                    const slot = findDescriptorBinding(set, descriptorID);
                    if (slot < 0) continue;
                    if (bindingFlags(layout, layoutID, binding.name) === ResourceFlags.STORAGE) {
                        storage.set(slot, format);
                    } else {
                        let compare = resources.getSampler(resources.vertex(name)).cmpFunc;
                        for (const item of data) compare = item.samplers.get(descriptorID)?.info.cmpFunc ?? compare;
                        const plane = binding.plane || this._viewOptions.get(name)?.plane;
                        overrides.set(descriptorID, {
                            format: plane === 1 && hasStencilFormat(format) ? 'stencil8' : format,
                            comparison: compare !== ComparisonFunc.ALWAYS,
                        });
                    }
                }
            }
            applyDataTextures(passEnd, data.length);
            if (overrides.size) sampling.set(frequency, overrides);
            return WebGPUDrawRecorder.snapshotBinding(table.prepareBindings(layoutID, frequency, `${id}`, data, views,
                passDataCount, storage, overrides));
        };
        const passBinding = prepare(stage, UpdateFrequency.PER_PASS);
        const phaseBinding = prepare(phase, UpdateFrequency.PER_PHASE);
        this._bindings[id] = { passBinding, phaseBinding, storageFormatOverrides: storage, samplingOverrides: sampling };

        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const kind = rg.w(child);
            if (kind === RenderGraphValue.RasterSubpass) {
                const subpass = rg.value(kind, child);
                const subLayout = passLayout(layout, rg, child, stage);
                const subViews = subpass.computeViews.size
                    ? new Map(Array.from(views.entries()).concat(Array.from(subpass.computeViews.entries()))) : views;
                this._prepareBindings(rg, child, subLayout === INVALID_ID ? stage : subLayout, phase, subViews,
                    [...data, rg.getData(child)], data.length + 1);
            } else if (kind === RenderGraphValue.Queue) {
                const queue = rg.value(kind, child);
                const queueStage = queue.passLayoutID === INVALID_ID ? stage : queue.passLayoutID;
                const phaseID = queuePhase(layout, rg, child, queueStage);
                const phaseStage = phaseID !== INVALID_ID ? layout.getParent(phaseID) : queueStage;
                const set0 = phaseStage !== INVALID_ID && layout.getLayout(phaseStage).getSet(UpdateFrequency.PER_PASS) ? phaseStage : phaseID;
                this._prepareBindings(rg, child, phaseID === INVALID_ID ? queueStage : set0, phaseID, views, [...data, rg.getData(child)], passDataCount);
            } else if (kind === RenderGraphValue.Scene || kind === RenderGraphValue.Blit || kind === RenderGraphValue.Dispatch) {
                if (kind === RenderGraphValue.Scene) {
                    const queue = this._resolveRenderQueue(child, rg.value(kind, child));
                    if (queue) this._sceneQueues.set(child, queue);
                } else if (kind === RenderGraphValue.Blit) {
                    const blit = rg.value(kind, child);
                    if (blit.blitType === BlitType.DRAW_2D) {
                        const batches = blit.camera?.scene?.batches;
                        if (batches) {
                            const vis = blit.camera!.visibility;
                            for (let b = 0; b < batches.length; ++b) {
                                const batch = batches[b];
                                if ((vis & batch.visFlags) && batch.model) this.localUniformPool.syncModel(batch.model);
                            }
                        }
                    } else if (blit.blitType === BlitType.DRAW_3D) {
                        for (let m = 0; m < blit.models.length; ++m) this.localUniformPool.syncModel(blit.models[m]);
                    }
                }
                const childData = rg.getData(child);
                if (childData.constants.size || childData.buffers.size || childData.textures.size || childData.samplers.size) {
                    this._prepareBindings(rg, child, stage, phase, views, [...data, childData], passDataCount);
                } else {
                    this._bindings[child] = this._bindings[id];
                }
            }
        }
    }

    private _textureBlockSize (format: GPUTextureFormat): [number, number] {
        if (format.startsWith('astc-')) {
            const [, w, h] = format.split(/[-x]/, 3);
            return [Number(w) || 1, Number(h) || 1];
        }
        if (/^(bc[1-7]|etc2-|eac-)/.test(format)) return [4, 4];
        return [1, 1];
    }

    private _encodeMigrations (encoder: GPUCommandEncoder): void {
        const migrations = this.resourceTable.consumePendingMigrations();
        for (let i = 0; i < migrations.length; ++i) {
            const migration = migrations[i];
            if (migration.kind === 'buffer') {
                encoder.copyBufferToBuffer(migration.source, 0, migration.target, 0, migration.size);
            } else {
                const { desc, source, target } = migration;
                const mipCount = desc.mipLevelCount ?? 1;
                const layers = desc.depthOrArrayLayers ?? 1;
                const is3D = desc.dimension === '3d';
                const [bw, bh] = this._textureBlockSize(desc.format);
                for (let mip = 0; mip < mipCount; ++mip) {
                    const mipW = Math.max(1, desc.width >> mip);
                    const mipH = Math.max(1, desc.height >> mip);
                    encoder.copyTextureToTexture(
                        { texture: source, mipLevel: mip, aspect: 'all' },
                        { texture: target, mipLevel: mip, aspect: 'all' },
                        {
                            width: Math.ceil(mipW / bw) * bw,
                            height: Math.ceil(mipH / bh) * bh,
                            depthOrArrayLayers: is3D ? Math.max(1, layers >> mip) : layers,
                        },
                    );
                }
            }
            this._transientResources.push({ destroy: () => this.resourceTable.destroyMigratedResource(migration) });
        }
    }

    private _encode (rg: RenderGraph, encoder: GPUCommandEncoder): void {
        this._encodeMigrations(encoder);
        const { plan, recorder } = this;
        let render: GPURenderPassEncoder | null = null;
        let currentTarget: ReturnType<WebGPUResourceTable['buildRenderPassDescriptor']> | null = null;
        let currentColorNames: string[] = [];
        let currentDepthName: string | null = null;
        let step = -1;
        let width = 0;
        let height = 0;
        for (let i = 0; i < plan.topPassCount; ++i) {
            if (!plan.alivePasses[i]) continue;
            const id = plan.topPassVerts[i];
            switch (rg.w(id)) {
            case RenderGraphValue.RasterPass: {
                const pass = rg.value(RenderGraphValue.RasterPass, id);
                const flags = plan.mergeFlags[i];
                if (flags & WebGPUPassMergeFlag.NEED_BEGIN) {
                    ++step;
                    let last = i;
                    while (!(plan.mergeFlags[last] & WebGPUPassMergeFlag.NEED_END)) ++last;
                    const built = this._rasterTarget(pass, rg.value(RenderGraphValue.RasterPass, plan.topPassVerts[last]), step, rg.getName(id));
                    currentTarget = built.result;
                    currentColorNames = built.colorNames;
                    currentDepthName = built.depthName;
                    ({ width, height } = currentTarget);
                    const clear = isPartialViewport(pass.viewport, width, height)
                        && Array.from(pass.rasterViews.values()).some((view) => view.loadOp === LoadOp.CLEAR)
                        ? this.builtinQuads.preparePartialClear(currentTarget, this._renderArea(pass.viewport, width, height)) : null;
                    render = encoder.beginRenderPass(currentTarget.descriptor);
                    recorder.beginRenderPass(render, currentTarget.targetSignature);
                    if (clear) recorder.recordPartialClear(clear);
                }
                this._recordRaster(rg, id, pass.viewport, width, height, pass.showStatistics, currentTarget!, currentColorNames, currentDepthName);
                if (flags & WebGPUPassMergeFlag.NEED_END) {
                    render!.end();
                    render = null;
                    currentTarget = null;
                    currentColorNames = [];
                    currentDepthName = null;
                }
                break;
            }
            case RenderGraphValue.Compute: {
                ++step;
                const compute = encoder.beginComputePass({ label: rg.getName(id) });
                recorder.beginComputePass(compute);
                this._recordCompute(rg, id);
                compute.end();
                break;
            }
            case RenderGraphValue.Copy:
                ++step;
                this._encodeCopy(encoder, rg.value(RenderGraphValue.Copy, id));
                break;
            case RenderGraphValue.Resolve:
                ++step;
                for (const pair of rg.value(RenderGraphValue.Resolve, id).resolvePairs) this._encodeResolve(encoder, pair, step);
                break;
            case RenderGraphValue.Move:
                ++step;
                for (const pair of rg.value(RenderGraphValue.Move, id).movePairs) this._copy(encoder, pair);
                break;
            default:
                break;
            }
        }
    }

    private _rasterTarget (first: RasterPass, last: RasterPass, step: number, label: string): {
        result: ReturnType<WebGPUResourceTable['buildRenderPassDescriptor']>;
        colorNames: string[];
        depthName: string | null;
    } {
        const colors: WebGPUColorAttachmentDesc[] = [];
        const colorNames: string[] = [];
        let depth: WebGPUDepthStencilAttachmentDesc | undefined;
        let depthName: string | null = null;
        const resolves = new Map<string, string>();
        const sg = first.subpassGraph;
        for (let s = 0; s < sg.nv(); ++s) {
            for (const pair of sg.getSubpass(s).resolvePairs) {
                if (pair.resolveFlags !== ResolveFlags.COLOR) throw new Error('WebGPU raster subpasses require color resolves');
                resolves.set(pair.source, pair.target);
            }
        }
        for (const [name, view] of first.rasterViews) {
            const texture = this.resourceTable.getTexture(name)!;
            const viewOptions = this._viewOptions.get(name);
            const storeOp = last.rasterViews.get(name)!.storeOp === StoreOp.STORE ? 'store' : 'discard';
            const isTransientLastUse = this._transientLastUse(name, step);
            const { loadOp, clearFlags, clearColor } = view;
            const scale = 2 ** (viewOptions?.baseMipLevel ?? 0);
            const discard = loadOp === LoadOp.DISCARD
                && !isPartialViewport(first.viewport, Math.max(1, Math.floor(texture.width / scale)), Math.max(1, Math.floor(texture.height / scale)));
            const load = (aspect: ClearFlagBit): GPULoadOp => (discard || (loadOp === LoadOp.CLEAR && !!(clearFlags & aspect)) ? 'clear' : 'load');
            if (view.attachmentType === AttachmentType.DEPTH_STENCIL) {
                const readOnly = view.accessType === AccessType.READ;
                depthName = name;
                depth = {
                    texture, viewOptions, isTransientLastUse, depthReadOnly: readOnly, stencilReadOnly: readOnly,
                    depthLoadOp: load(ClearFlagBit.DEPTH), depthStoreOp: storeOp,
                    depthClearValue: discard ? 1 : clearColor.x,
                    stencilLoadOp: load(ClearFlagBit.STENCIL), stencilStoreOp: storeOp,
                    stencilClearValue: discard ? 0 : clearColor.y,
                };
            } else if (view.attachmentType === AttachmentType.RENDER_TARGET) {
                const resolve = resolves.get(name);
                colorNames.push(name);
                colors.push({
                    texture, viewOptions, isTransientLastUse, storeOp, loadOp: load(ClearFlagBit.COLOR),
                    clearValue: { r: clearColor.x, g: clearColor.y, b: clearColor.z, a: clearColor.w },
                    depthSlice: texture.dimension === '3d' ? 0 : undefined,
                    resolveTarget: resolve ? this.resourceTable.getTexture(resolve) : null,
                    resolveViewOptions: resolve ? this._viewOptions.get(resolve) : undefined,
                });
            }
        }
        return { result: this.resourceTable.buildRenderPassDescriptor(colors, depth, label), colorNames, depthName };
    }

    private _transientLastUse (name: string, step: number): boolean {
        const graph = this._resources;
        const id = resourceRoot(graph, graph.vertex(name));
        return this._transientTextures.has(id) && this.plan.resLastUse[id] === step;
    }

    private _renderArea (viewport: Readonly<Viewport> | undefined, width: number, height: number): Rect {
        if (!viewport || !hasViewport(viewport)) return new Rect(0, 0, width, height);
        return this._scissor(viewport.left, viewport.top, viewport.width, viewport.height, width, height);
    }

    private _scissor (x: number, y: number, w: number, h: number, width: number, height: number): Rect {
        const left = Math.min(width, Math.max(0, Math.floor(x)));
        const top = Math.min(height, Math.max(0, Math.floor(y)));
        return new Rect(left, top, Math.max(0, Math.min(width, Math.floor(x + w)) - left),
            Math.max(0, Math.min(height, Math.floor(y + h)) - top));
    }

    private _setViewport (viewport: Readonly<Viewport> | undefined, width: number, height: number, area?: Rect): void {
        const rect = area ?? this._renderArea(viewport, width, height);
        this.recorder.setViewport(rect.x, rect.y, rect.width, rect.height, viewport?.minDepth, viewport?.maxDepth);
        this.recorder.setScissorRect(rect.x, rect.y, rect.width, rect.height);
    }

    private _recordRaster (
        rg: RenderGraph, id: number, inheritedViewport: Readonly<Viewport> | undefined, width: number, height: number, showStatistics: boolean,
        target: ReturnType<WebGPUResourceTable['buildRenderPassDescriptor']>, colorNames: readonly string[], depthName: string | null,
    ): void {
        const { recorder } = this;
        let viewport = inheritedViewport && hasViewport(inheritedViewport) ? inheritedViewport : undefined;
        let phase = INVALID_ID;
        const kind = rg.w(id);
        if (kind === RenderGraphValue.Queue) {
            const queue = rg.value(kind, id);
            phase = queue.phaseID;
            if (queue.viewport && hasViewport(queue.viewport)) viewport = queue.viewport;
        } else if (kind === RenderGraphValue.RasterSubpass) {
            const subpass = rg.value(kind, id);
            if (hasViewport(subpass.viewport)) viewport = subpass.viewport;
            showStatistics ||= subpass.showStatistics;
        }
        this._setViewport(viewport, width, height);
        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            const bindings = this._bindings[child] ?? this._bindings[id] ?? EMPTY_BINDINGS;
            switch (rg.w(child)) {
            case RenderGraphValue.Queue:
            case RenderGraphValue.RasterSubpass:
                this._recordRaster(rg, child, viewport, width, height, showStatistics, target, colorNames, depthName);
                break;
            case RenderGraphValue.Viewport:
                viewport = rg.value(RenderGraphValue.Viewport, child);
                this._setViewport(viewport, width, height);
                break;
            case RenderGraphValue.Clear: {
                const views = rg.value(RenderGraphValue.Clear, child);
                const clearMask = colorNames.map(() => false);
                const clearColors: (readonly [number, number, number, number] | null)[] = colorNames.map(() => null);
                let clearDepth = false;
                let depthValue = 1;
                let clearStencil = false;
                let stencilValue = 0;
                for (let c = 0; c < views.length; ++c) {
                    const cv = views[c];
                    const colorIdx = colorNames.indexOf(cv.slotName);
                    if (colorIdx >= 0 && (cv.clearFlags & ClearFlagBit.COLOR)) {
                        clearMask[colorIdx] = true;
                        clearColors[colorIdx] = [cv.clearColor.x, cv.clearColor.y, cv.clearColor.z, cv.clearColor.w];
                    }
                    if (depthName && cv.slotName === depthName) {
                        if (cv.clearFlags & ClearFlagBit.DEPTH) {
                            clearDepth = true;
                            depthValue = cv.clearColor.x;
                        }
                        if (cv.clearFlags & ClearFlagBit.STENCIL) {
                            clearStencil = true;
                            stencilValue = cv.clearColor.y;
                        }
                    }
                }
                const clear = this.builtinQuads.prepareTargetClear(
                    target, this._renderArea(viewport, width, height), clearMask, clearColors, clearDepth, depthValue, clearStencil, stencilValue,
                );
                if (clear) {
                    recorder.recordPartialClear(clear);
                    this._setViewport(viewport, width, height);
                }
                break;
            }
            case RenderGraphValue.Scene: {
                const scene = rg.value(RenderGraphValue.Scene, child);
                const camera = scene.light.probe?.camera ?? scene.camera;
                const shadows = this._sceneData.shadows;
                const light = shadows.enabled && shadows.type === ShadowType.ShadowMap && (scene.flags & SceneFlags.SHADOW_CASTER)
                    ? scene.light.light : null;
                const area = !viewport && camera ? getRenderArea(camera, width, height, light, scene.light.level) : undefined;
                this._setViewport(viewport, width, height, area && this._scissor(area.x, area.y, area.width, area.height, width, height));
                const queue = this._sceneQueues.get(child);
                if (queue) recorder.recordRenderQueue(queue, scene.flags, bindings);
                if (scene.flags & SceneFlags.GEOMETRY && camera?.geometryRenderer) {
                    recorder.recordGeometry(camera.geometryRenderer, this._sceneData, bindings);
                }
                break;
            }
            case RenderGraphValue.Blit: {
                this._setViewport(viewport, width, height);
                const blit = rg.value(RenderGraphValue.Blit, child);
                const camera = blit.camera;
                if (!viewport && camera && blit.blitType !== BlitType.DRAW_PROFILE) {
                    const area = getRenderArea(camera, width, height);
                    this._setViewport(undefined, width, height, this._scissor(area.x, area.y, area.width, area.height, width, height));
                }
                switch (blit.blitType) {
                case BlitType.FULLSCREEN_QUAD: recorder.recordBlit(blit, bindings); break;
                case BlitType.DRAW_2D: recorder.recordUI(blit.camera!.scene!.batches, blit.camera!.visibility, phase, bindings); break;
                case BlitType.DRAW_3D: recorder.recordModels(blit.models, bindings); break;
                case BlitType.DRAW_PROFILE:
                    recorder.recordProfiler(this._pipeline?.profiler ?? null, showStatistics, this._renderArea(viewport, width, height), bindings);
                    break;
                default: break;
                }
                break;
            }
            default:
                break;
            }
        }
    }

    private _recordCompute (rg: RenderGraph, id: number): void {
        for (const edge of rg.children(id)) {
            const child = rg.child(edge);
            if (rg.h(RenderGraphValue.Dispatch, child)) {
                this.recorder.dispatch(rg.value(RenderGraphValue.Dispatch, child), this._bindings[child]);
            } else if (rg.h(RenderGraphValue.Queue, child)) {
                this._recordCompute(rg, child);
            }
        }
    }

    private _encodeCopy (encoder: GPUCommandEncoder, pass: CopyPass): void {
        for (const pair of pass.uploadPairs) {
            const upload = this._uploads.get(pair);
            if (!upload) continue;
            const targetSlice = this.resourceTable.getBufferSlice(pair.target)!;
            encoder.copyBufferToBuffer(upload.buffer, 0, targetSlice.buffer, targetSlice.offset, upload.size);
        }
        for (const pair of pass.copyPairs) this._copy(encoder, pair);
    }

    private _copy (encoder: GPUCommandEncoder, pair: CopyPair | MovePair): void {
        const { source, target, mipLevels, numSlices, targetMostDetailedMip, targetFirstSlice, targetPlaneSlice } = pair;
        const table = this.resourceTable;
        const sourceSlice = table.getBufferSlice(source);
        if (sourceSlice) {
            const targetSlice = table.getBufferSlice(target)!;
            const size = Math.min(sourceSlice.size, targetSlice.size);
            if (size <= 0 || (sourceSlice.buffer === targetSlice.buffer && sourceSlice.offset === targetSlice.offset)) return;
            if (sourceSlice.buffer === targetSlice.buffer) {
                const temp = this.bridge.device.createBuffer({ size, usage: GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST });
                this._transientResources.push(temp);
                encoder.copyBufferToBuffer(sourceSlice.buffer, sourceSlice.offset, temp, 0, size);
                encoder.copyBufferToBuffer(temp, 0, targetSlice.buffer, targetSlice.offset, size);
            } else {
                encoder.copyBufferToBuffer(sourceSlice.buffer, sourceSlice.offset, targetSlice.buffer, targetSlice.offset, size);
            }
            return;
        }
        const copy = 'sourceMostDetailedMip' in pair ? pair : null;
        this._copyTexture(encoder, source, target, mipLevels, numSlices,
            copy?.sourceMostDetailedMip ?? 0, copy?.sourceFirstSlice ?? 0, copy?.sourcePlaneSlice ?? 0,
            targetMostDetailedMip, targetFirstSlice, targetPlaneSlice);
    }

    private _copyTexture (
        encoder: GPUCommandEncoder, source: string, target: string, mipLevels: number, numSlices: number,
        srcMip: number, srcLayer: number, srcPlane: number, dstMip: number, dstLayer: number, dstPlane: number, aspect?: GPUTextureAspect,
    ): void {
        const src = this.resourceTable.getTexture(source)!;
        const dst = this.resourceTable.getTexture(target)!;
        const srcView = this._viewOptions.get(source);
        const dstView = this._viewOptions.get(target);
        const srcBaseMip = srcView?.baseMipLevel ?? 0;
        const dstBaseMip = dstView?.baseMipLevel ?? 0;
        const srcBaseLayer = srcView?.baseArrayLayer ?? 0;
        const dstBaseLayer = dstView?.baseArrayLayer ?? 0;
        const levels = Math.min(mipLevels, (srcView?.mipLevelCount ?? src.mipLevelCount - srcBaseMip) - srcMip,
            (dstView?.mipLevelCount ?? dst.mipLevelCount - dstBaseMip) - dstMip);
        const validateCopyAspect = (texture: GPUTexture, pairPlane: number, viewPlane?: number): GPUTextureAspect => {
            if (hasStencilFormat(texture.format) && texture.format !== 'stencil8') {
                if (aspect && aspect !== 'all') {
                    throw new Error(`WebGPU copyTextureToTexture requires aspect 'all' for combined depth-stencil format ${texture.format}`);
                }
                if (viewPlane !== undefined || pairPlane > 0) {
                    throw new Error(`WebGPU copyTextureToTexture does not support single-plane copy for combined depth-stencil format ${texture.format}`);
                }
                return 'all';
            }
            return aspect ?? 'all';
        };
        const srcAspect = validateCopyAspect(src, srcPlane, srcView?.plane);
        const dstAspect = validateCopyAspect(dst, dstPlane, dstView?.plane);
        const [bw, bh] = this._textureBlockSize(src.format);
        for (let i = 0; i < levels; ++i) {
            const sm = srcBaseMip + srcMip + i;
            const dm = dstBaseMip + dstMip + i;
            const scale = (size: number, mip: number): number => Math.max(1, size >> mip);
            const srcLayers = srcView?.arrayLayerCount ?? scale(src.depthOrArrayLayers, src.dimension === '3d' ? sm : 0) - srcBaseLayer;
            const dstLayers = dstView?.arrayLayerCount ?? scale(dst.depthOrArrayLayers, dst.dimension === '3d' ? dm : 0) - dstBaseLayer;
            const copyW = Math.min(scale(src.width, sm), scale(dst.width, dm));
            const copyH = Math.min(scale(src.height, sm), scale(dst.height, dm));
            encoder.copyTextureToTexture(
                { texture: src, mipLevel: sm, origin: { z: srcBaseLayer + srcLayer }, aspect: srcAspect },
                { texture: dst, mipLevel: dm, origin: { z: dstBaseLayer + dstLayer }, aspect: dstAspect },
                {
                    width: Math.ceil(copyW / bw) * bw,
                    height: Math.ceil(copyH / bh) * bh,
                    depthOrArrayLayers: Math.min(numSlices, srcLayers - srcLayer, dstLayers - dstLayer),
                },
            );
        }
    }

    private _encodeResolve (encoder: GPUCommandEncoder, pair: ResolvePair, step: number): void {
        const { source, target, resolveFlags } = pair;
        const texture = this.resourceTable.getTexture(source)!;
        if (texture.sampleCount === 1) {
            const aspect = resolveFlags === ResolveFlags.DEPTH ? 'depth-only' : resolveFlags === ResolveFlags.STENCIL ? 'stencil-only' : 'all';
            this._copyTexture(encoder, source, target, 1, 1, 0, 0, 0, 0, 0, 0, aspect);
            return;
        }
        if (resolveFlags !== ResolveFlags.COLOR) throw new Error('WebGPU multisample resolves require color attachments');
        const { descriptor } = this.resourceTable.buildRenderPassDescriptor([{
            texture, viewOptions: this._viewOptions.get(source), loadOp: 'load', storeOp: 'store',
            resolveTarget: this.resourceTable.getTexture(target)!, resolveViewOptions: this._viewOptions.get(target),
            isTransientLastUse: this._transientLastUse(source, step),
        }]);
        encoder.beginRenderPass(descriptor).end();
    }

    private _writeStats (): void {
        const device: Device | undefined = this._pipeline?.device;
        if (!device) return;
        const { drawCalls, instances, triangles } = this.recorder.stats;
        Object.assign(device, { _numDrawCalls: drawCalls, _numInstances: instances, _numTris: triangles });
        Object.assign(device.queue, { numDrawCalls: drawCalls, numInstances: instances, numTris: triangles });
    }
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

    constructor (private readonly _layout?: LayoutGraphData) {}

    public compile (rg: RenderGraph, resGraph: ResourceGraph): void {
        const layout = this._layout;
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
                    if (this.alivePasses[g] && hasPassHazard(resGraph, rg.value(RenderGraphValue.RasterPass, this.topPassVerts[g]), curr)) {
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
            this._recordLifetimes(resGraph, kind, rg.object(vertID), step, layout, layout ? passLayout(layout, rg, vertID) : INVALID_ID);
        }
    }

    private _isNeeded (resGraph: ResourceGraph, name: string): boolean {
        const id = resGraph.find(name);
        if (id === INVALID_ID) return true;
        const root = resourceRoot(resGraph, id);
        return !!this._needed[root] || !isTransient(resGraph.getTraits(root).residency) || !isTransient(resGraph.getTraits(id).residency);
    }

    private _setNeeded (resGraph: ResourceGraph, name: string, val: number): void {
        let id = resGraph.find(name);
        while (id !== INVALID_ID && isResourceView(resGraph, id)) {
            if (!val && resGraph.h(ResourceGraphValue.SubresourceView, id)) return;
            id = resGraph.getParent(id);
        }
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
                    if (rv.accessType !== AccessType.READ && hasResourceAlias(resGraph, pass.computeViews, name)) {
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
                if (id === INVALID_ID) continue;
                const { width, height, format } = resGraph.getDesc(id);
                const partial = isPartialViewport(pass.viewport, width, height);
                const aspects = attachmentAspects(format, v);
                const partialClear = v.loadOp === LoadOp.CLEAR && (v.clearFlags & aspects) !== aspects;
                this._setNeeded(resGraph, name, +(v.accessType !== AccessType.WRITE || v.loadOp === LoadOp.LOAD || partial || partialClear));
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
                if (p.mipLevels === INVALID_ID && p.numSlices === INVALID_ID
                    && !p.sourceMostDetailedMip && !p.sourceFirstSlice && !p.sourcePlaneSlice
                    && !p.targetMostDetailedMip && !p.targetFirstSlice && !p.targetPlaneSlice) {
                    const srcId = resGraph.find(p.source);
                    const dstId = resGraph.find(p.target);
                    if (srcId !== INVALID_ID && dstId !== INVALID_ID) {
                        const srcDesc = resGraph.getDesc(srcId);
                        const dstDesc = resGraph.getDesc(dstId);
                        const fullOverwrite = srcDesc.dimension === dstDesc.dimension
                            && srcDesc.width >= dstDesc.width
                            && (srcDesc.dimension === ResourceDimension.BUFFER
                                || (srcDesc.height >= dstDesc.height
                                    && srcDesc.depthOrArraySize >= dstDesc.depthOrArraySize
                                    && srcDesc.mipLevels >= dstDesc.mipLevels));
                        if (fullOverwrite) this._setNeeded(resGraph, p.target, 0);
                    }
                }
                this._setNeeded(resGraph, p.source, 1);
            }
            for (let i = pass.uploadPairs.length - 1; i >= 0; --i) {
                const p = pass.uploadPairs[i];
                const id = resGraph.find(p.target);
                if (id !== INVALID_ID) {
                    const desc = resGraph.getDesc(id);
                    if (desc.dimension === ResourceDimension.BUFFER && p.source.byteLength === desc.width) this._setNeeded(resGraph, p.target, 0);
                }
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
                if (p.resolveFlags === ResolveFlags.COLOR || p.resolveFlags === (ResolveFlags.DEPTH | ResolveFlags.STENCIL)) {
                    this._setNeeded(resGraph, p.target, 0);
                }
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
                if (p.mipLevels === INVALID_ID && p.numSlices === INVALID_ID && !p.targetMostDetailedMip
                    && !p.targetFirstSlice && !p.targetPlaneSlice) this._setNeeded(resGraph, p.target, 0);
                this._setNeeded(resGraph, p.source, 1);
            }
            return true;
        }
        return false;
    }

    private _recordLifetimes (
        resGraph: ResourceGraph, type: RenderGraphValue, obj: unknown, step: number, layout: LayoutGraphData | undefined, layoutID: number,
    ): void {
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
            this._touchComputeViews(resGraph, pass.computeViews, step, layout, layoutID);
        } else if (type === RenderGraphValue.Compute) {
            this._touchComputeViews(resGraph, (obj as ComputePass).computeViews, step, layout, layoutID);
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
                const id = resGraph.find(rp.source);
                const multisampled = id !== INVALID_ID && resGraph.getDesc(resourceRoot(resGraph, id)).sampleCount > 1;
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

    private _touchComputeViews (
        resGraph: ResourceGraph, viewsMap: Map<string, ComputeView[]>, step: number, layout: LayoutGraphData | undefined, layoutID: number,
    ): void {
        for (const [name, views] of viewsMap) {
            const id = resourceRoot(resGraph, resGraph.find(name));
            if (id === INVALID_ID) continue;
            const desc = resGraph.getDesc(id);
            const readFlag = desc.dimension === ResourceDimension.BUFFER
                ? ((desc.flags & ResourceFlags.STORAGE) || !(desc.flags & ResourceFlags.UNIFORM) ? ResourceFlags.STORAGE : ResourceFlags.UNIFORM)
                : (desc.flags & ResourceFlags.STORAGE && !(desc.flags & ResourceFlags.SAMPLED) ? ResourceFlags.STORAGE : ResourceFlags.SAMPLED);
            let flags = ResourceFlags.NONE;
            for (const v of views) {
                flags |= v.accessType === AccessType.READ ? bindingFlags(layout, layoutID, v.name) || readFlag : ResourceFlags.STORAGE;
            }
            this._touch(resGraph, name, step, flags);
        }
    }

    private _touch (resGraph: ResourceGraph, name: string, step: number, flags: ResourceFlags): void {
        let id = resGraph.find(name);
        while (id !== INVALID_ID) {
            if (this.resFirstUse[id] === -1) this.resFirstUse[id] = step;
            this.resLastUse[id] = step;
            this.resUsedFlags[id] |= flags;
            if (!isResourceView(resGraph, id)) break;
            id = resGraph.getParent(id);
        }
    }
}
