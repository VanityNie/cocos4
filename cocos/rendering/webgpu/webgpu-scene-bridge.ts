/*
 Copyright (c) 2026 Xiamen Yaji Software Co., Ltd.

 https://www.cocos.com/

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 of the Software, and to permit persons to whom the Software is furnished to do
 so, subject to the following conditions:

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

import {
    Address,
    BufferUsageBit,
    ComparisonFunc,
    Filter,
    Format,
    FormatInfos,
    SamplerInfo,
    ShaderStageFlagBit,
    TextureType,
    ViewDimension,
} from '../../gfx';
import type {
    Buffer,
    DescriptorSet,
    Device,
    InputAssembler,
    Shader,
    Swapchain,
    Texture,
} from '../../gfx';
import type { Pass } from '../../render-scene/core/pass';
import {
    DescriptorTypeOrder,
    LayoutGraphDataValue,
} from '../custom/layout-graph';
import type {
    DescriptorSetData,
    DescriptorSetLayoutData,
    LayoutGraphData,
} from '../custom/layout-graph';
import type { ResourceGraph } from '../custom/render-graph';
import { UpdateFrequency } from '../custom/types';
import { createWebGPUCapabilities } from './webgpu-capabilities';
import type { WebGPUCapabilities } from './webgpu-capabilities';
import {
    gfxAddressToGPU,
    gfxBlendFactorToGPU,
    gfxBlendOpToGPU,
    gfxCompareToGPUCompare,
    gfxCullModeToGPU,
    gfxFilterToGPU,
    gfxFormatToGPUTextureFormat,
    gfxFormatToGPUVertexFormat,
    gfxMemoryAccessToStorageBufferType,
    gfxMemoryAccessToStorageTextureAccess,
    gfxPrimitiveToGPUTopology,
    gfxStageToGPUShaderStage,
    gfxStencilOpToGPU,
    gfxTextureTypeToGPUViewDimension,
    gfxViewDimensionToGPU,
    resolveTextureSampling,
    textureSamplingOverridesKey,
    usesConstantBlendFactor,
} from './webgpu-format-utils';
import type { WebGPUTextureSamplingOverrides } from './webgpu-format-utils';
import {
    DEFAULT_PASS_BINDING_IDLE_FRAMES,
    DEFAULT_SAMPLER_BINDING_OFFSET,
} from './webgpu-pass-binding-table';
import type {
    IWebGPUBindingHost,
    WebGPUBufferSlice,
    WebGPUDefaultTextureOptions,
    WebGPUSamplerBindingOptions,
} from './webgpu-pass-binding-table';
import type {
    IWebGPUPipelineHost,
    WebGPUBlendTargetDesc,
    WebGPUComputeProgramDesc,
    WebGPUGraphicsProgramDesc,
    WebGPURenderStateDesc,
    WebGPUShaderAttribute,
    WebGPUVertexStreamLayout,
} from './webgpu-pipeline-cache';
import { WebGPUResourceTable } from './webgpu-resource-table';
import type {
    IWebGPUResourceHost,
    WebGPUTextureViewOptions,
} from './webgpu-resource-table';
import type { WebGPULocalUniformPool } from './webgpu-local-uniform-pool';

const INVALID_ID = 0xFFFFFFFF;
const DEFAULT_STORAGE_BUFFER_SIZE = 256;
const TEX_USAGE_SAMPLED = 0x04;
const TEX_USAGE_STORAGE = 0x08;
const TEX_USAGE_RENDER_ATTACHMENT = 0x10;
const BUF_USAGE_COPY_DST = 0x08;
const BUF_USAGE_VERTEX = 0x20;
const BUF_USAGE_UNIFORM = 0x40;
const BUF_USAGE_STORAGE = 0x80;

const DEFAULT_SAMPLER_INFO = new SamplerInfo(
    Filter.LINEAR,
    Filter.LINEAR,
    Filter.NONE,
    Address.CLAMP,
    Address.CLAMP,
    Address.CLAMP,
);
const DEFAULT_COMPARISON_SAMPLER_INFO = new SamplerInfo().copy(DEFAULT_SAMPLER_INFO);
DEFAULT_COMPARISON_SAMPLER_INFO.cmpFunc = ComparisonFunc.LESS_EQUAL;

const SAMPLER_OPT_DEFAULT: WebGPUSamplerBindingOptions = {};
const SAMPLER_OPT_NON_FILTERING: WebGPUSamplerBindingOptions = { nonFiltering: true };
const SAMPLER_OPT_COMPARISON: WebGPUSamplerBindingOptions = { comparison: true };

export interface WebGPUSceneBridgeInit {
    readonly device: GPUDevice;
    readonly context?: GPUCanvasContext | null;
    readonly layoutGraph: LayoutGraphData;
    readonly resourceGraph: ResourceGraph;
    readonly capabilities?: WebGPUCapabilities;
    readonly float32Filterable?: boolean;
    readonly samplerBindingOffset?: number;
    readonly memoryStatus?: { textureSize: number; bufferSize: number } | null;
}

export interface WebGPUExtractedDrawInfo {
    readonly vertexCount: number;
    readonly firstVertex: number;
    readonly indexCount: number;
    readonly firstIndex: number;
    readonly vertexOffset: number;
    readonly instanceCount: number;
    readonly firstInstance: number;
}

export interface WebGPUExtractedDrawBindings {
    readonly vertexBuffers: readonly (WebGPUBufferSlice | null)[];
    readonly indexBuffer: WebGPUBufferSlice | null;
    readonly indexFormat: GPUIndexFormat | undefined;
    readonly indirectBuffer: WebGPUBufferSlice | null;
    readonly drawInfo: WebGPUExtractedDrawInfo;
}

export interface WebGPUExtractedRenderState {
    readonly state: WebGPURenderStateDesc;
    readonly blendColor: readonly [number, number, number, number] | null;
}

/** `writable` 表示 Shader 可写的 Storage 槽位；可写槽缺来源时禁止回退到共享默认资源。 */
export type CompiledSlotMeta = { readonly binding: number; readonly writable: boolean } & (
    { readonly kind: 'buffer'; readonly isUniformBuffer: boolean }
    | { readonly kind: 'sampler'; readonly samplerGfxBinding: number; readonly samplerOptions: WebGPUSamplerBindingOptions }
    | {
        readonly kind: 'texture' | 'storageTexture';
        readonly dimension: GPUTextureViewDimension;
        readonly sampleType?: GPUTextureSampleType;
        readonly multisampled?: boolean;
        readonly storageFormat?: GPUTextureFormat;
    }
);

export interface WebGPUCompiledSetInfo {
    readonly layout: GPUBindGroupLayout;
    readonly layoutUID: number;
    readonly isEmpty: boolean;
    readonly dynamicOffsetCount: number;
    readonly localDynamicSlotIndex: number;
    readonly localBinding: number;
    readonly isPureLocalSet: boolean;
    readonly slots: readonly CompiledSlotMeta[];
}

export interface WebGPUProgramLayoutInfo {
    readonly pipelineLayout: GPUPipelineLayout;
    readonly set1: WebGPUCompiledSetInfo;
    readonly set2: WebGPUCompiledSetInfo;
    readonly set1Data: DescriptorSetData | undefined;
    readonly set2Data: DescriptorSetData | undefined;
}

interface TrackedSlotResource {
    readonly resource: { readonly resourceVersion: number };
    readonly version: number;
}

interface TrackedSampler {
    readonly sampler: NativeGfxSamplerShape;
    readonly hasInfo: boolean;
    readonly minFilter: Filter;
    readonly magFilter: Filter;
    readonly mipFilter: Filter;
    readonly addressU: Address;
    readonly addressV: Address;
    readonly addressW: Address;
    readonly maxAnisotropy: number;
    readonly cmpFunc: ComparisonFunc;
    readonly mipLODMin: number;
    readonly mipLODMax: number;
}

interface CachedSetEntry {
    readonly layoutUID: number;
    readonly bindingVersion: number;
    readonly poolVersion: number;
    readonly hasUnversioned: boolean;
    readonly group: GPUBindGroup;
    readonly trackedResources: readonly TrackedSlotResource[];
    readonly trackedSamplers: readonly TrackedSampler[];
}

interface NativeGfxDeviceShape {
    readonly nativeDevice?: GPUDevice;
    readonly context?: GPUCanvasContext;
}

interface NativeGfxTextureShape {
    getTextureHandle? (): unknown;
    readonly isTextureView?: boolean;
    readonly viewInfo?: {
        readonly type?: TextureType;
        readonly textureType?: TextureType;
        readonly format: Format;
        readonly baseLevel: number;
        readonly levelCount: number;
        readonly baseLayer: number;
        readonly layerCount: number;
    };
    readonly info?: {
        readonly type: TextureType;
        readonly format: Format;
    };
    readonly gpuTexture?: {
        readonly gpuTexture?: GPUTexture | null;
    } | null;
}

interface NativeGfxBufferShape {
    readonly size?: number;
    readonly gpuBuffer?: {
        readonly gpuBuffer?: GPUBuffer | null;
        readonly gpuOffset?: number;
        readonly size?: number;
    } | null;
}

type NativeGfxSamplerInfo = Readonly<SamplerInfo> & { readonly mipLODRange?: readonly [number, number] };

interface NativeGfxSamplerShape {
    readonly info?: NativeGfxSamplerInfo;
    readonly samplerInfo?: NativeGfxSamplerInfo;
}

interface NativeGfxShaderStageShape {
    readonly type: ShaderStageFlagBit;
    readonly attrs?: Map<number, unknown>;
    readonly gpuShader?: {
        readonly module?: GPUShaderModule;
        readonly entryPoint?: string;
    } | null;
}

interface NativeGfxShaderShape {
    readonly attributes: readonly {
        readonly name: string;
        readonly location: number;
        readonly format: Format;
    }[];
    readonly gpuShader?: {
        readonly gpuStages?: readonly NativeGfxShaderStageShape[];
    } | null;
}

interface CachedVertexLayout {
    readonly hash: number;
    readonly strides: readonly number[];
    readonly layouts: readonly WebGPUVertexStreamLayout[];
}

export function stridesMatch (strides: readonly number[], vertexBuffers: readonly Buffer[]): boolean {
    if (strides.length !== vertexBuffers.length) return false;
    for (let i = 0; i < strides.length; ++i) {
        if (strides[i] !== vertexBuffers[i].stride) return false;
    }
    return true;
}

interface UnwrappedTextureViewEntry {
    readonly format: GPUTextureFormat | undefined;
    readonly dimension: GPUTextureViewDimension | undefined;
    readonly aspect: GPUTextureAspect;
    readonly baseMipLevel: number;
    readonly mipLevelCount: number | undefined;
    readonly baseArrayLayer: number;
    readonly arrayLayerCount: number | undefined;
    readonly view: GPUTextureView;
}

function isGPUTextureLike (val: unknown): val is GPUTexture {
    return typeof val === 'object' && val !== null && typeof (val as GPUTexture).createView === 'function';
}

function isGPUBufferLike (val: unknown): val is GPUBuffer {
    return typeof val === 'object' && val !== null && typeof (val as GPUBuffer).destroy === 'function'
        && !('createView' in val);
}

function storageFormatOverridesKey (overrides?: ReadonlyMap<number, GPUTextureFormat>): string {
    return overrides?.size
        ? Array.from(overrides).sort((a, b) => a[0] - b[0]).map(([binding, format]) => `${binding}=${format}`).join('|')
        : '';
}

function hasResourceVersion (resource: object): resource is TrackedSlotResource['resource'] {
    return 'resourceVersion' in resource && typeof resource.resourceVersion === 'number';
}

function captureTrackedSampler (sampler: NativeGfxSamplerShape): TrackedSampler {
    const info = sampler.info ?? sampler.samplerInfo;
    if (!info) {
        return {
            sampler, hasInfo: false, minFilter: Filter.NONE, magFilter: Filter.NONE, mipFilter: Filter.NONE,
            addressU: Address.WRAP, addressV: Address.WRAP, addressW: Address.WRAP,
            maxAnisotropy: 0, cmpFunc: ComparisonFunc.NEVER, mipLODMin: 0, mipLODMax: 0,
        };
    }
    return {
        sampler,
        hasInfo: true,
        minFilter: info.minFilter,
        magFilter: info.magFilter,
        mipFilter: info.mipFilter,
        addressU: info.addressU,
        addressV: info.addressV,
        addressW: info.addressW,
        maxAnisotropy: info.maxAnisotropy,
        cmpFunc: info.cmpFunc,
        mipLODMin: info.mipLODRange ? info.mipLODRange[0] : -1,
        mipLODMax: info.mipLODRange ? info.mipLODRange[1] : -1,
    };
}

function samplerMatches (tracked: TrackedSampler): boolean {
    const info = tracked.sampler.info ?? tracked.sampler.samplerInfo;
    if (!info) return !tracked.hasInfo;
    if (!tracked.hasInfo) return false;
    const lodMin = info.mipLODRange ? info.mipLODRange[0] : -1;
    const lodMax = info.mipLODRange ? info.mipLODRange[1] : -1;
    return info.minFilter === tracked.minFilter
        && info.magFilter === tracked.magFilter
        && info.mipFilter === tracked.mipFilter
        && info.addressU === tracked.addressU
        && info.addressV === tracked.addressV
        && info.addressW === tracked.addressW
        && info.maxAnisotropy === tracked.maxAnisotropy
        && info.cmpFunc === tracked.cmpFunc
        && lodMin === tracked.mipLODMin
        && lodMax === tracked.mipLODMax;
}

/**
 * Single read-only unwrap and extract boundary between Cocos scene/asset objects
 * and the pure-native WebGPU rendering core (`cocos/rendering/webgpu/*`).
 */
export class WebGPUSceneBridge
    implements IWebGPUResourceHost, IWebGPUPipelineHost, IWebGPUBindingHost {
    public readonly device: GPUDevice;
    public readonly capabilities: WebGPUCapabilities;
    public readonly float32Filterable: boolean;

    private readonly _context: GPUCanvasContext | null;
    private readonly _memoryStatus: { textureSize: number; bufferSize: number } | null;
    private readonly _layoutGraph: LayoutGraphData;
    private readonly _resourceGraph: ResourceGraph;
    private readonly _samplerBindingOffset: number;
    private _resourceTable: WebGPUResourceTable | null = null;
    private _standaloneViews: WebGPUResourceTable | null = null;
    private _localPool: WebGPULocalUniformPool | null = null;
    private readonly _pureLocalBindGroups = new Map<number, { version: number; group: GPUBindGroup }>();

    private readonly _uids = new WeakMap<object, number>();
    private _nextUID = 1;
    private _serial = 0;

    private _emptySetInfo: WebGPUCompiledSetInfo | null = null;
    private _emptyBindGroup: GPUBindGroup | null = null;
    private readonly _samplerGfxBindings = new WeakMap<GPUBindGroupLayoutEntry, number>();
    private _dsBindGroupCache = new WeakMap<DescriptorSet, CachedSetEntry[]>();
    private readonly _fallbackBindGroups = new Map<string, { group: GPUBindGroup; uids: number[]; lastSerial: number }>();
    private readonly _bgEntriesScratch: GPUBindGroupEntry[] = [];
    private readonly _bgUidsScratch: number[] = [];
    private readonly _bglCache = new Map<string, WebGPUCompiledSetInfo>();
    private readonly _pipelineLayoutCache = new Map<string, GPUPipelineLayout>();
    private readonly _programLayouts = new Map<number, Map<string, WebGPUProgramLayoutInfo>>();
    private readonly _programLayoutsWithOverrides = new Map<string, WebGPUProgramLayoutInfo>();
    private readonly _samplerPool = new Map<string, GPUSampler>();

    private readonly _defaultTextures = new Map<string, GPUTexture>();
    private readonly _defaultViews = new Map<string, GPUTextureView>();
    private _defaultStorageBuffer: GPUBuffer | null = null;
    private readonly _storageWriteSinks = new Map<string, GPUBuffer>();
    private _defaultVertexBuffer: GPUBuffer | null = null;
    private _defaultVertexBufferSlice: WebGPUBufferSlice | null = null;

    private _unwrappedTextureViews = new WeakMap<GPUTexture, UnwrappedTextureViewEntry[]>();
    private readonly _graphicsProgramCache = new WeakMap<object, WebGPUGraphicsProgramDesc>();
    private readonly _computeProgramCache = new WeakMap<object, WebGPUComputeProgramDesc>();
    private readonly _vertexLayoutCache = new WeakMap<object, CachedVertexLayout>();

    constructor (init: WebGPUSceneBridgeInit) {
        this.device = init.device;
        this._context = init.context ?? null;
        this._memoryStatus = init.memoryStatus ?? null;
        this._layoutGraph = init.layoutGraph;
        this._resourceGraph = init.resourceGraph;
        this._samplerBindingOffset = init.samplerBindingOffset ?? DEFAULT_SAMPLER_BINDING_OFFSET;
        const capabilities = init.capabilities ?? createWebGPUCapabilities(init.device);
        this.capabilities = !init.capabilities && init.float32Filterable !== undefined
            ? { ...capabilities, float32Filterable: init.float32Filterable } : capabilities;
        this.float32Filterable = this.capabilities.float32Filterable;
    }

    public static fromGfxDevice (
        gfxDevice: Device,
        layoutGraph: LayoutGraphData,
        resourceGraph: ResourceGraph,
        samplerBindingOffset = DEFAULT_SAMPLER_BINDING_OFFSET,
    ): WebGPUSceneBridge {
        const raw = gfxDevice as unknown as NativeGfxDeviceShape;
        if (!raw.nativeDevice) {
            throw new Error('WebGPUSceneBridge: gfx.Device does not expose a native GPUDevice');
        }
        return new WebGPUSceneBridge({
            device: raw.nativeDevice,
            context: raw.context ?? null,
            memoryStatus: gfxDevice.memoryStatus,
            layoutGraph,
            resourceGraph,
            samplerBindingOffset,
        });
    }

    public attachResourceTable (table: WebGPUResourceTable): void {
        this._resourceTable = table;
    }

    public attachLocalUniformPool (pool: WebGPULocalUniformPool | null): void {
        if (this._localPool === pool) return;
        this._localPool = pool;
        this._pureLocalBindGroups.clear();
        this._bglCache.clear();
        this._programLayouts.clear();
        this._programLayoutsWithOverrides.clear();
        this._dsBindGroupCache = new WeakMap();
    }

    public get localUniformPool (): WebGPULocalUniformPool | null {
        return this._localPool;
    }

    public uidOf (obj: object): number {
        let id = this._uids.get(obj);
        if (id === undefined) {
            id = this._nextUID++;
            this._uids.set(obj, id);
        }
        return id;
    }

    public beginFrame (serial = this._serial + 1): void {
        this._serial = serial;
        this._standaloneViews?.beginFrame(serial);
    }

    public endFrameSweep (maxIdleFrames = DEFAULT_PASS_BINDING_IDLE_FRAMES): void {
        const cutoff = this._serial - maxIdleFrames;
        for (const [key, entry] of this._fallbackBindGroups) {
            if (entry.lastSerial < cutoff) {
                this._fallbackBindGroups.delete(key);
            }
        }
        this._standaloneViews?.endFrameSweep(maxIdleFrames);
    }

    // -------------------------------------------------------------------------
    // Per-node external texture imports (Swapchain color, Swapchain depth, External)
    // -------------------------------------------------------------------------

    public onMemoryDelta (kind: 'texture' | 'buffer', deltaBytes: number): void {
        const status = this._memoryStatus;
        if (!status || !deltaBytes) return;
        if (kind === 'texture') status.textureSize = Math.max(0, status.textureSize + deltaBytes);
        else status.bufferSize = Math.max(0, status.bufferSize + deltaBytes);
    }

    public importSwapchainColor (name: string): GPUTexture | null {
        if (!this._context || !this._resourceTable) return null;
        const currTex = this._context.getCurrentTexture();
        if (!currTex) return null;
        this._resourceTable.importTexture(name, currTex);
        return currTex;
    }

    public importSwapchainDepth (name: string, swapchain: Swapchain): GPUTexture | null {
        if (!this._resourceTable) return null;
        const depthTex = this.unwrapTexture(swapchain.depthStencilTexture);
        if (!depthTex) return null;
        this._resourceTable.importTexture(name, depthTex);
        return depthTex;
    }

    public importExternalTexture (name: string, gfxTexture: Texture | GPUTexture): GPUTexture | null {
        if (!this._resourceTable) return null;
        const nativeTex = this.unwrapTexture(gfxTexture);
        if (!nativeTex) return null;
        const viewOptions = this._extractGfxTextureViewOptions(gfxTexture);
        this._resourceTable.importTexture(name, nativeTex, viewOptions);
        return nativeTex;
    }

    public unbindExternalTexture (name: string, gfxTexture?: Texture | GPUTexture): void {
        if (!this._resourceTable) return;
        const nativeTex = gfxTexture ? (this.unwrapTexture(gfxTexture) ?? undefined) : undefined;
        this._resourceTable.unbindExternalTexture(name, nativeTex);
    }

    public unbindExternalBuffer (name: string, gfxBuffer?: Buffer | GPUBuffer): void {
        if (!this._resourceTable) return;
        const nativeBuf = gfxBuffer ? this.unwrapBufferSlice(gfxBuffer)?.buffer : undefined;
        this._resourceTable.unbindExternalBuffer(name, nativeBuf);
    }

    private _extractGfxTextureViewOptions (gfxTexture: Texture | GPUTexture): WebGPUTextureViewOptions | undefined {
        if (!('viewInfo' in gfxTexture) || !gfxTexture.viewInfo) return undefined;
        const { viewInfo, info, isTextureView } = gfxTexture;
        const basePlane = viewInfo.basePlane ?? 0;
        const hasSubrange = isTextureView
            || viewInfo.baseLevel > 0
            || viewInfo.baseLayer > 0
            || basePlane > 0
            || viewInfo.levelCount !== info.levelCount
            || viewInfo.layerCount !== info.layerCount
            || viewInfo.format !== info.format
            || viewInfo.type !== info.type;
        if (!hasSubrange) return undefined;
        return {
            format: viewInfo.format !== info.format ? (gfxFormatToGPUTextureFormat(viewInfo.format) ?? undefined) : undefined,
            dimension: viewInfo.type !== info.type ? gfxTextureTypeToGPUViewDimension(viewInfo.type) : undefined,
            baseMipLevel: viewInfo.baseLevel,
            mipLevelCount: viewInfo.levelCount,
            baseArrayLayer: viewInfo.baseLayer,
            arrayLayerCount: viewInfo.layerCount,
            plane: basePlane > 0 ? basePlane : undefined,
        };
    }

    // -------------------------------------------------------------------------
    // Native 4-Set GPUBindGroupLayout & GPUPipelineLayout construction
    // -------------------------------------------------------------------------

    public getEmptyBindGroupLayout (): GPUBindGroupLayout {
        return this._getEmptySetInfo().layout;
    }

    private _getEmptySetInfo (): WebGPUCompiledSetInfo {
        if (!this._emptySetInfo) {
            const layout = this.device.createBindGroupLayout({ entries: [] });
            this._emptySetInfo = {
                layout,
                layoutUID: this.uidOf(layout),
                isEmpty: true,
                dynamicOffsetCount: 0,
                localDynamicSlotIndex: -1,
                localBinding: -1,
                isPureLocalSet: false,
                slots: [],
            };
        }
        return this._emptySetInfo;
    }

    public getBindGroupLayout (
        layoutID: number,
        frequency: UpdateFrequency,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroupLayout | null {
        if (layoutID === INVALID_ID) return null;
        const setData = this._layoutGraph.getLayout(layoutID).getSet(frequency);
        return setData
            ? this._getOrCreateSetInfo(setData, storageFormatOverrides, samplingOverrides, frequency === UpdateFrequency.PER_INSTANCE).layout
            : null;
    }

    public getPipelineLayout (
        phaseID: number,
        programName: string,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: ReadonlyMap<UpdateFrequency, WebGPUTextureSamplingOverrides>,
    ): GPUPipelineLayout {
        return this.getProgramLayoutInfo(phaseID, programName, storageFormatOverrides, samplingOverrides).pipelineLayout;
    }

    public getProgramLayoutInfo (
        phaseID: number,
        programName: string,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: ReadonlyMap<UpdateFrequency, WebGPUTextureSamplingOverrides>,
    ): WebGPUProgramLayoutInfo {
        const set1Data = this._getProgramSetData(phaseID, programName, UpdateFrequency.PER_BATCH);
        const set2Data = this._getProgramSetData(phaseID, programName, UpdateFrequency.PER_INSTANCE);

        if (!storageFormatOverrides?.size && !samplingOverrides?.size) {
            let programs = this._programLayouts.get(phaseID);
            if (!programs) {
                programs = new Map();
                this._programLayouts.set(phaseID, programs);
            }
            let info = programs.get(programName);
            if (!info || info.set1Data !== set1Data || info.set2Data !== set2Data) {
                info = this._createProgramLayoutInfo(phaseID, set1Data, set2Data);
                programs.set(programName, info);
            }
            return info;
        }

        const samplingKey = Array.from(samplingOverrides ?? [])
            .sort((a, b) => a[0] - b[0])
            .map(([frequency, overrides]) => [frequency, textureSamplingOverridesKey(overrides)]);
        const key = JSON.stringify([phaseID, programName, storageFormatOverridesKey(storageFormatOverrides), samplingKey]);
        let info = this._programLayoutsWithOverrides.get(key);
        if (!info || info.set1Data !== set1Data || info.set2Data !== set2Data) {
            info = this._createProgramLayoutInfo(phaseID, set1Data, set2Data, storageFormatOverrides, samplingOverrides);
            this._programLayoutsWithOverrides.set(key, info);
        }
        return info;
    }

    private _createProgramLayoutInfo (
        phaseID: number,
        set1Data: DescriptorSetData | undefined,
        set2Data: DescriptorSetData | undefined,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: ReadonlyMap<UpdateFrequency, WebGPUTextureSamplingOverrides>,
    ): WebGPUProgramLayoutInfo {
        const lg = this._layoutGraph;
        const emptySet = this._getEmptySetInfo();
        const empty = emptySet.layout;

        // Set 0: PER_PASS from parent subpass/pass (fallback to phase itself)
        let set0 = empty;
        let set3 = empty;

        if (phaseID !== INVALID_ID) {
            const parentID = lg.getParent(phaseID);
            const passSampling = samplingOverrides?.get(UpdateFrequency.PER_PASS);
            if (parentID !== INVALID_ID) {
                set0 = this.getBindGroupLayout(parentID, UpdateFrequency.PER_PASS, storageFormatOverrides, passSampling) ?? empty;
            }
            if (set0 === empty) {
                set0 = this.getBindGroupLayout(phaseID, UpdateFrequency.PER_PASS, storageFormatOverrides, passSampling) ?? empty;
            }

            // Set 3: PER_PHASE from phase
            set3 = this.getBindGroupLayout(
                phaseID, UpdateFrequency.PER_PHASE, storageFormatOverrides, samplingOverrides?.get(UpdateFrequency.PER_PHASE),
            ) ?? empty;
        }

        const set1 = set1Data
            ? this._getOrCreateSetInfo(set1Data, storageFormatOverrides, samplingOverrides?.get(UpdateFrequency.PER_BATCH), false) : emptySet;
        const set2 = set2Data
            ? this._getOrCreateSetInfo(set2Data, storageFormatOverrides, samplingOverrides?.get(UpdateFrequency.PER_INSTANCE), true) : emptySet;
        const key = `${this.uidOf(set0)}|${set1.layoutUID}|${set2.layoutUID}|${this.uidOf(set3)}`;
        let pipelineLayout = this._pipelineLayoutCache.get(key);
        if (!pipelineLayout) {
            pipelineLayout = this.device.createPipelineLayout({
                bindGroupLayouts: [set0, set1.layout, set2.layout, set3],
            });
            this._pipelineLayoutCache.set(key, pipelineLayout);
        }
        return { pipelineLayout, set1, set2, set1Data, set2Data };
    }

    private _getProgramSetData (phaseID: number, programName: string, frequency: UpdateFrequency): DescriptorSetData | undefined {
        if (phaseID === INVALID_ID) return undefined;
        const lg = this._layoutGraph;
        let setData: DescriptorSetData | undefined;
        if (lg.h(LayoutGraphDataValue.RenderPhase, phaseID)) {
            const phase = lg.value(LayoutGraphDataValue.RenderPhase, phaseID);
            const index = phase.shaderIndex.get(programName);
            if (index !== undefined) setData = phase.shaderPrograms[index]?.layout.getSet(frequency);
        }
        return setData ?? lg.getLayout(phaseID).getSet(frequency);
    }

    public getEmptyBindGroup (): GPUBindGroup {
        return this._emptyBindGroup ??= this.device.createBindGroup({ layout: this.getEmptyBindGroupLayout(), entries: [] });
    }

    public getProgramDynamicOffsetCount (
        phaseID: number,
        programName: string,
        frequency: UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): number {
        const setData = this._getProgramSetData(phaseID, programName, frequency);
        return setData
            ? this._getOrCreateSetInfo(setData, storageFormatOverrides, samplingOverrides, frequency === UpdateFrequency.PER_INSTANCE).dynamicOffsetCount
            : 0;
    }

    public extractBindGroup (
        phaseID: number, programName: string, frequency: UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE,
        descriptorSet?: DescriptorSet | null, storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroup {
        const overrides = samplingOverrides?.size ? new Map([[frequency, samplingOverrides]]) : undefined;
        const info = this.getProgramLayoutInfo(phaseID, programName, storageFormatOverrides, overrides);
        return this.extractBindGroupForSet(frequency === UpdateFrequency.PER_BATCH ? info.set1 : info.set2, descriptorSet);
    }

    public extractBindGroupForSet (setInfo: WebGPUCompiledSetInfo, descriptorSet?: DescriptorSet | null, useLocalPool = false): GPUBindGroup {
        if (setInfo.isEmpty) return this.getEmptyBindGroup();
        const pool = useLocalPool ? this._localPool : null;
        if (pool && setInfo.isPureLocalSet) {
            const cachedPure = this._pureLocalBindGroups.get(setInfo.layoutUID);
            if (cachedPure && cachedPure.version === pool.version) {
                return cachedPure.group;
            }
            const group = this.device.createBindGroup({
                layout: setInfo.layout,
                entries: [{ binding: setInfo.localBinding, resource: { buffer: pool.gpuBuffer, offset: 0, size: pool.bindingSize } }],
            });
            this._pureLocalBindGroups.set(setInfo.layoutUID, { version: pool.version, group });
            return group;
        }
        const bindingVersion = descriptorSet && 'bindingVersion' in descriptorSet ? descriptorSet.bindingVersion : undefined;
        if (!descriptorSet || typeof bindingVersion !== 'number') {
            return this._getFallbackBindGroup(setInfo, descriptorSet, pool);
        }

        const { layout, layoutUID } = setInfo;
        const poolVersion = pool ? pool.version : 0;
        let cachedSets = this._dsBindGroupCache.get(descriptorSet);
        if (!cachedSets) {
            cachedSets = [];
            this._dsBindGroupCache.set(descriptorSet, cachedSets);
        }
        let index = 0;
        while (index < cachedSets.length && cachedSets[index].layoutUID !== layoutUID) ++index;
        const cached = cachedSets[index];
        if (cached && !cached.hasUnversioned && cached.bindingVersion === bindingVersion && cached.poolVersion === poolVersion) {
            const tracked = cached.trackedResources;
            let valid = true;
            for (let i = 0; i < tracked.length; ++i) {
                if (tracked[i].resource.resourceVersion !== tracked[i].version) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                const samplers = cached.trackedSamplers;
                for (let i = 0; i < samplers.length; ++i) {
                    if (!samplerMatches(samplers[i])) {
                        valid = false;
                        break;
                    }
                }
            }
            if (valid) return cached.group;
        }

        const trackedResources: TrackedSlotResource[] = [];
        const trackedSamplers: TrackedSampler[] = [];
        const hasUnversioned = this._resolveBindGroupEntries(setInfo, descriptorSet, trackedResources, trackedSamplers, pool);
        const group = this.device.createBindGroup({ layout, entries: this._bgEntriesScratch });
        this._bgEntriesScratch.length = 0;
        cachedSets[index] = {
            layoutUID,
            bindingVersion,
            poolVersion,
            hasUnversioned,
            group,
            trackedResources,
            trackedSamplers,
        };
        return group;
    }

    private _resolveBindGroupEntries (
        setInfo: WebGPUCompiledSetInfo, descriptorSet: DescriptorSet | null | undefined, trackedResources?: TrackedSlotResource[],
        trackedSamplers?: TrackedSampler[], localPool?: WebGPULocalUniformPool | null,
    ): boolean {
        const entries = this._bgEntriesScratch;
        entries.length = 0;
        let hasUnversioned = false;
        for (const slot of setInfo.slots) {
            const { binding } = slot;
            let resource: GPUBindingResource;
            let source: object | null | undefined;
            if (slot.kind === 'buffer') {
                if (localPool && binding === setInfo.localBinding) {
                    resource = { buffer: localPool.gpuBuffer, offset: 0, size: localPool.bindingSize };
                } else {
                    source = descriptorSet?.getBuffer(binding);
                    const slice = this.unwrapBufferSlice(source);
                    // set1/set2 按程序精确反射，可写槽一定被 Shader 写入，缺来源即为配置错误。
                    if (!slice && slot.writable) throw new Error(`Missing WebGPU writable storage buffer at binding ${binding}`);
                    const buffer = slice?.buffer ?? this.getDefaultStorageBuffer();
                    const offset = slice?.offset ?? 0;
                    let size = (slice && slice.size > 0) ? slice.size : Math.max(0, buffer.size - offset);
                    if (slot.isUniformBuffer) size = Math.min(size, this.capabilities.maxUniformBufferBindingSize);
                    resource = { buffer, offset, size };
                }
            } else if (slot.kind === 'sampler') {
                const sampler = descriptorSet?.getSampler(slot.samplerGfxBinding);
                if (sampler && trackedSamplers) trackedSamplers.push(captureTrackedSampler(sampler));
                resource = (sampler && this.unwrapSampler(sampler, slot.samplerOptions)) ?? this.getDefaultSampler(slot.samplerOptions);
            } else {
                source = descriptorSet?.getTexture(binding);
                const { dimension, sampleType, multisampled, storageFormat } = slot;
                const role = slot.kind === 'storageTexture' ? 'storage' : 'sampled';
                const unwrappedView = source ? this.unwrapTextureView(source, { role, dimension }) : null;
                if (!unwrappedView && slot.writable) throw new Error(`Missing WebGPU writable storage texture at binding ${binding}`);
                resource = unwrappedView ?? this.getDefaultTextureView({
                    dimension, sampleType, multisampled, storageFormat,
                });
            }
            if (trackedResources && source) {
                if (hasResourceVersion(source)) trackedResources.push({ resource: source, version: source.resourceVersion });
                else hasUnversioned = true;
            }
            entries.push({ binding, resource });
        }
        return hasUnversioned;
    }

    private _getFallbackBindGroup (
        setInfo: WebGPUCompiledSetInfo, descriptorSet?: DescriptorSet | null, localPool?: WebGPULocalUniformPool | null,
    ): GPUBindGroup {
        this._resolveBindGroupEntries(setInfo, descriptorSet, undefined, undefined, localPool);
        const { layout, layoutUID, slots } = setInfo;
        const entries = this._bgEntriesScratch;
        const uids = this._bgUidsScratch;
        uids.length = 0;
        let key = String(layoutUID);
        for (let i = 0; i < entries.length; ++i) {
            const { resource } = entries[i];
            let uid: number;
            if (slots[i].kind === 'buffer') {
                const { buffer, offset, size } = resource as GPUBufferBinding;
                uid = this.uidOf(buffer);
                key += `:${offset}:${size}`;
            } else {
                uid = this.uidOf(resource);
            }
            uids.push(uid);
            key += `|${uid}`;
        }
        const cached = this._fallbackBindGroups.get(key);
        if (cached) {
            cached.lastSerial = this._serial;
            entries.length = 0;
            uids.length = 0;
            return cached.group;
        }
        const group = this.device.createBindGroup({ layout, entries });
        this._fallbackBindGroups.set(key, { group, uids: uids.slice(), lastSerial: this._serial });
        entries.length = 0;
        uids.length = 0;
        return group;
    }

    public onResourceEvict (uid: number): void {
        for (const [key, entry] of this._fallbackBindGroups) if (entry.uids.includes(uid)) this._fallbackBindGroups.delete(key);
    }

    private _getOrCreateSetInfo (
        setData: DescriptorSetData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
        isLocalSet = false,
    ): WebGPUCompiledSetInfo {
        const useDynamicLocal = isLocalSet && this._localPool !== null;
        let key = String(this.uidOf(setData));
        if (useDynamicLocal) key += '|L';
        if (storageFormatOverrides?.size) key += `|${storageFormatOverridesKey(storageFormatOverrides)}`;
        if (samplingOverrides?.size) key += `;${textureSamplingOverridesKey(samplingOverrides)}`;
        let setInfo = this._bglCache.get(key);
        if (!setInfo) {
            const built = this._buildBGLEntries(setData.descriptorSetLayoutData, storageFormatOverrides, samplingOverrides, useDynamicLocal);
            setInfo = built.entries.length ? this._compileSetInfo(built.entries, built.localBinding) : this._getEmptySetInfo();
            this._bglCache.set(key, setInfo);
        }
        return setInfo;
    }

    private _compileSetInfo (entries: GPUBindGroupLayoutEntry[], localBinding = -1): WebGPUCompiledSetInfo {
        const layout = this.device.createBindGroupLayout({ entries });
        let dynamicOffsetCount = 0;
        let localDynamicSlotIndex = -1;
        const dynamicBindings: number[] = [];
        const slots: CompiledSlotMeta[] = [];
        for (const entry of entries) {
            const { binding, buffer, sampler, storageTexture, texture } = entry;
            if (buffer) {
                if (buffer.hasDynamicOffset) {
                    ++dynamicOffsetCount;
                    dynamicBindings.push(binding);
                }
                slots.push({ binding, kind: 'buffer', isUniformBuffer: buffer.type === 'uniform', writable: buffer.type === 'storage' });
            } else if (sampler) {
                const samplerOptions = sampler.type === 'comparison' ? SAMPLER_OPT_COMPARISON
                    : sampler.type === 'non-filtering' ? SAMPLER_OPT_NON_FILTERING : SAMPLER_OPT_DEFAULT;
                slots.push({ binding, kind: 'sampler', samplerGfxBinding: this._samplerGfxBindings.get(entry) ?? binding, samplerOptions, writable: false });
            } else {
                slots.push({
                    binding,
                    kind: storageTexture ? 'storageTexture' : 'texture',
                    dimension: (storageTexture ?? texture)!.viewDimension!,
                    sampleType: texture?.sampleType,
                    multisampled: texture?.multisampled,
                    storageFormat: storageTexture?.format,
                    writable: !!storageTexture && storageTexture.access !== 'read-only',
                });
            }
        }
        if (localBinding >= 0) {
            dynamicBindings.sort((a, b) => a - b);
            localDynamicSlotIndex = dynamicBindings.indexOf(localBinding);
        }
        const isPureLocalSet = localDynamicSlotIndex === 0 && slots.length === 1;
        return {
            layout,
            layoutUID: this.uidOf(layout),
            isEmpty: false,
            dynamicOffsetCount,
            localDynamicSlotIndex,
            localBinding,
            isPureLocalSet,
            slots,
        };
    }

    private _buildBGLEntries (
        layoutData: DescriptorSetLayoutData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
        useDynamicLocal = false,
    ): { entries: GPUBindGroupLayoutEntry[]; localBinding: number } {
        const entries: GPUBindGroupLayoutEntry[] = [];
        let localBinding = -1;
        const { descriptorBlocks, bindingMap } = layoutData;
        for (const block of descriptorBlocks) {
            const visibility = gfxStageToGPUShaderStage(block.visibility);
            for (let i = 0; i < block.descriptors.length; ++i) {
                const desc = block.descriptors[i];
                const binding = bindingMap.get(desc.descriptorID) ?? (block.offset + i);
                switch (block.type) {
                case DescriptorTypeOrder.UNIFORM_BUFFER: {
                    const isDynamicLocal = useDynamicLocal && this._layoutGraph.valueNames[desc.descriptorID] === 'CCLocal';
                    if (isDynamicLocal) localBinding = binding;
                    entries.push({ binding, visibility, buffer: { type: 'uniform', hasDynamicOffset: isDynamicLocal } });
                    break;
                }
                case DescriptorTypeOrder.DYNAMIC_UNIFORM_BUFFER:
                    entries.push({ binding, visibility, buffer: { type: 'uniform', hasDynamicOffset: true } });
                    break;
                case DescriptorTypeOrder.STORAGE_BUFFER:
                    entries.push({
                        binding,
                        visibility,
                        buffer: {
                            type: gfxMemoryAccessToStorageBufferType(block.accessType),
                            hasDynamicOffset: false,
                        },
                    });
                    break;
                case DescriptorTypeOrder.DYNAMIC_STORAGE_BUFFER:
                    entries.push({
                        binding,
                        visibility,
                        buffer: {
                            type: gfxMemoryAccessToStorageBufferType(block.accessType),
                            hasDynamicOffset: true,
                        },
                    });
                    break;
                case DescriptorTypeOrder.SAMPLER:
                case DescriptorTypeOrder.TEXTURE:
                case DescriptorTypeOrder.INPUT_ATTACHMENT:
                case DescriptorTypeOrder.SAMPLER_TEXTURE: {
                    const isSampler = block.type === DescriptorTypeOrder.SAMPLER;
                    const multisampled = !isSampler && (block.viewDimension === ViewDimension.TEX2DMS || block.viewDimension === ViewDimension.TEX2DMS_ARRAY);
                    const sampling = samplingOverrides?.get(desc.descriptorID);
                    const format = sampling?.format ?? this.resolveSampledTextureFormat(block.format, desc.descriptorID);
                    const { sampleType, samplerType } = resolveTextureSampling(block.sampleType, format, this.float32Filterable, sampling?.comparison, multisampled);
                    if (isSampler) {
                        entries.push({ binding, visibility, sampler: { type: samplerType } });
                        break;
                    }
                    entries.push({
                        binding,
                        visibility,
                        texture: {
                            sampleType,
                            viewDimension: gfxViewDimensionToGPU(block.viewDimension),
                            multisampled,
                        },
                    });
                    if (block.type === DescriptorTypeOrder.SAMPLER_TEXTURE) {
                        const samplerEntry: GPUBindGroupLayoutEntry = {
                            binding: binding + this._samplerBindingOffset,
                            visibility,
                            sampler: { type: samplerType },
                        };
                        this._samplerGfxBindings.set(samplerEntry, binding);
                        entries.push(samplerEntry);
                    }
                    break;
                }
                case DescriptorTypeOrder.STORAGE_IMAGE: {
                    const format = this.resolveStorageImageFormat(block.format, binding, desc.descriptorID, storageFormatOverrides);
                    entries.push({
                        binding,
                        visibility,
                        storageTexture: {
                            access: gfxMemoryAccessToStorageTextureAccess(block.accessType),
                            format,
                            viewDimension: gfxViewDimensionToGPU(block.viewDimension),
                        },
                    });
                    break;
                }
                default:
                    break;
                }
            }
        }
        return { entries, localBinding };
    }

    public resolveSampledTextureFormat (blockFormat: Format, descriptorID: number): GPUTextureFormat | null {
        return gfxFormatToGPUTextureFormat(blockFormat) ?? this._getGraphTextureFormat(descriptorID);
    }

    public resolveStorageImageFormat (
        blockFormat: Format,
        binding: number,
        descriptorID: number,
        overrides?: ReadonlyMap<number, GPUTextureFormat>,
    ): GPUTextureFormat {
        if (blockFormat !== Format.UNKNOWN) {
            const mapped = gfxFormatToGPUTextureFormat(blockFormat);
            if (mapped) return mapped;
        }
        const overridden = overrides?.get(binding);
        if (overridden) return overridden;
        return this._getGraphTextureFormat(descriptorID) ?? 'rgba8unorm';
    }

    private _getGraphTextureFormat (descriptorID: number): GPUTextureFormat | null {
        const name = this._layoutGraph.valueNames[descriptorID];
        if (name && this._resourceGraph.contains(name)) {
            const vid = this._resourceGraph.vertex(name);
            const desc = this._resourceGraph.getDesc(vid);
            return gfxFormatToGPUTextureFormat(desc.format);
        }
        return null;
    }

    // -------------------------------------------------------------------------
    // IWebGPUBindingHost: named & unwrapped resources + native Sampler pool + fallbacks
    // -------------------------------------------------------------------------

    public getTextureViewByName (name: string, options?: WebGPUTextureViewOptions): GPUTextureView | null {
        if (!this._resourceTable) return null;
        const tex = this._resourceTable.getTexture(name);
        if (!tex) return null;
        return this._resourceTable.getTextureView(tex, options);
    }

    public getBufferByName (name: string): WebGPUBufferSlice | null {
        return this._resourceTable?.getBufferSlice(name) ?? null;
    }

    public getSamplerByName (name: string, options?: WebGPUSamplerBindingOptions): GPUSampler | null {
        if (!this._resourceGraph.contains(name)) return null;
        const vid = this._resourceGraph.vertex(name);
        const info = this._resourceGraph.getSampler(vid);
        return this.getOrCreateSampler(info, options);
    }

    public unwrapTexture (tex: object | null | undefined): GPUTexture | null {
        if (!tex) return null;
        if (isGPUTextureLike(tex)) return tex;
        const raw = tex as NativeGfxTextureShape;
        if (typeof raw.getTextureHandle === 'function') {
            const handle = raw.getTextureHandle();
            if (isGPUTextureLike(handle)) return handle;
        }
        const fallback = raw.gpuTexture?.gpuTexture;
        return fallback && isGPUTextureLike(fallback) ? fallback : null;
    }

    public unwrapTextureView (tex: object, options?: WebGPUTextureViewOptions): GPUTextureView | null {
        const nativeTex = this.unwrapTexture(tex);
        if (!nativeTex) return null;

        const raw = tex as NativeGfxTextureShape;
        const vi = raw.isTextureView === true || !raw.info ? raw.viewInfo : undefined;
        const type = vi?.type ?? vi?.textureType ?? raw.info?.type;
        const role = options?.role ?? 'sampled';
        const viewFormat = vi && gfxFormatToGPUTextureFormat(vi.format);
        const combined = viewFormat === 'depth24plus-stencil8' || viewFormat === 'depth32float-stencil8';

        const attachment = role === 'color-attachment' || role === 'resolve-target' || role === 'depth-attachment';
        const dimension = options?.dimension
            ?? (type !== undefined ? gfxTextureTypeToGPUViewDimension(type)
                : (attachment ? (nativeTex.dimension === '3d' && role === 'color-attachment' ? '3d' : '2d') : undefined));
        const format = options?.format ?? (role === 'sampled' && combined ? undefined : viewFormat ?? undefined);
        const baseMipLevel = options?.baseMipLevel ?? vi?.baseLevel ?? 0;
        const mipLevelCount = role === 'storage' ? 1 : (options?.mipLevelCount ?? vi?.levelCount ?? (attachment ? 1 : undefined));
        const baseArrayLayer = options?.baseArrayLayer ?? vi?.baseLayer ?? 0;
        const arrayLayerCount = options?.arrayLayerCount ?? vi?.layerCount ?? (attachment ? 1 : undefined);
        let aspect: GPUTextureAspect = options?.aspect ?? 'all';
        if (options?.aspect === undefined && role === 'sampled') {
            const texFmt = nativeTex.format;
            if (texFmt === 'depth24plus-stencil8' || texFmt === 'depth32float-stencil8') {
                aspect = options?.plane === 1 ? 'stencil-only' : 'depth-only';
            } else if (texFmt === 'depth16unorm' || texFmt === 'depth24plus' || texFmt === 'depth32float') {
                aspect = 'depth-only';
            }
        }

        let entries = this._unwrappedTextureViews.get(nativeTex);
        if (!entries) {
            entries = [];
            this._unwrappedTextureViews.set(nativeTex, entries);
        }
        for (let i = 0; i < entries.length; ++i) {
            const entry = entries[i];
            if (entry.format === format && entry.dimension === dimension && entry.aspect === aspect
                && entry.baseMipLevel === baseMipLevel && entry.mipLevelCount === mipLevelCount
                && entry.baseArrayLayer === baseArrayLayer && entry.arrayLayerCount === arrayLayerCount) {
                return entry.view;
            }
        }
        const view = nativeTex.createView({
            format, dimension, aspect, baseMipLevel, mipLevelCount, baseArrayLayer, arrayLayerCount,
        });
        entries.push({ format, dimension, aspect, baseMipLevel, mipLevelCount, baseArrayLayer, arrayLayerCount, view });
        return view;
    }

    public unwrapBufferSlice (buf: object | null | undefined): WebGPUBufferSlice | null {
        if (!buf) return null;
        const raw = buf as NativeGfxBufferShape;
        const inner = raw.gpuBuffer;
        if (inner?.gpuBuffer) {
            return {
                buffer: inner.gpuBuffer,
                offset: inner.gpuOffset ?? 0,
                size: inner.size ?? raw.size ?? inner.gpuBuffer.size ?? 0,
            };
        }
        return !('gpuBuffer' in raw) && isGPUBufferLike(buf) ? { buffer: buf, offset: 0, size: buf.size } : null;
    }

    public getOrCreateSampler (
        info: Readonly<SamplerInfo>,
        options?: WebGPUSamplerBindingOptions,
    ): GPUSampler {
        const nonFiltering = options?.nonFiltering === true;
        const comparison = options?.comparison === true;

        const minFilter: GPUFilterMode = nonFiltering ? 'nearest' : gfxFilterToGPU(info.minFilter);
        const magFilter: GPUFilterMode = nonFiltering ? 'nearest' : gfxFilterToGPU(info.magFilter);
        const mipmapFilter: GPUMipmapFilterMode = nonFiltering ? 'nearest' : gfxFilterToGPU(info.mipFilter);
        const addressModeU = gfxAddressToGPU(info.addressU);
        const addressModeV = gfxAddressToGPU(info.addressV);
        const addressModeW = gfxAddressToGPU(info.addressW);
        const maxAnisotropy = (!nonFiltering && minFilter === 'linear' && magFilter === 'linear' && mipmapFilter === 'linear')
            ? Math.max(1, info.maxAnisotropy || 1)
            : 1;
        const compare = comparison ? gfxCompareToGPUCompare(info.cmpFunc) : undefined;

        const key = `${minFilter}|${magFilter}|${mipmapFilter}|${addressModeU}|${addressModeV}|${addressModeW}|${maxAnisotropy}|${compare ?? ''}`;
        let gpuSampler = this._samplerPool.get(key);
        if (!gpuSampler) {
            const desc: GPUSamplerDescriptor = {
                minFilter,
                magFilter,
                mipmapFilter,
                addressModeU,
                addressModeV,
                addressModeW,
                maxAnisotropy,
                ...(compare ? { compare } : {}),
            };
            gpuSampler = this.device.createSampler(desc);
            this._samplerPool.set(key, gpuSampler);
        }
        return gpuSampler;
    }

    public unwrapSampler (sampler: object, options?: WebGPUSamplerBindingOptions): GPUSampler | null {
        if (!sampler) return null;
        const raw = sampler as NativeGfxSamplerShape;
        const info = raw.info ?? raw.samplerInfo;
        if (info) {
            return this.getOrCreateSampler(info, options);
        }
        return this.getDefaultSampler(options);
    }

    public getDefaultTextureView (options: WebGPUDefaultTextureOptions): GPUTextureView {
        const dimension = options.dimension;
        const sampleType = options.sampleType ?? 'float';
        const multisampled = options.multisampled === true && dimension === '2d';
        const sampleCount = multisampled ? 4 : 1;
        const format = options.storageFormat ?? this._defaultFormatForSampleType(sampleType, options.multisampled);
        const usage = TEX_USAGE_SAMPLED | (options.storageFormat ? TEX_USAGE_STORAGE
            : multisampled || sampleType === 'depth' ? TEX_USAGE_RENDER_ATTACHMENT : 0);
        const key = `${dimension}|${format}|${sampleCount}|${usage}${options.writable ? `|w:${options.writableSlot ?? ''}` : ''}`;

        let view = this._defaultViews.get(key);
        if (view) return view;

        const texDimension: GPUTextureDimension = dimension === '1d'
            ? '1d'
            : (dimension === '3d' ? '3d' : '2d');
        const depthOrArrayLayers = (dimension === 'cube' || dimension === 'cube-array') ? 6 : 1;

        const tex = this.device.createTexture({
            size: texDimension === '1d'
                ? { width: 1 }
                : { width: 1, height: 1, depthOrArrayLayers },
            dimension: texDimension,
            format,
            sampleCount,
            usage,
            label: `default:${key}`,
        });
        view = tex.createView({
            dimension,
            aspect: !options.storageFormat && sampleType === 'depth' ? 'depth-only' : 'all',
        });
        this._defaultTextures.set(key, tex);
        this._defaultViews.set(key, view);
        return view;
    }

    public getDefaultSampler (options?: WebGPUSamplerBindingOptions): GPUSampler {
        return this.getOrCreateSampler(options?.comparison === true ? DEFAULT_COMPARISON_SAMPLER_INFO : DEFAULT_SAMPLER_INFO, options);
    }

    /**
     * 可写槽缺来源时使用独立的只写汇（仅 STORAGE 用途），绝不与只读/Uniform 默认资源共用：
     * PER_PASS/PER_PHASE 集是多个 Shader 布局的并集，当前 Shader 可能并不使用该槽。
     * 汇只会以 writable storage 用途出现在 usage scope 中，写入内容不被任何绑定读取。
     */
    public getDefaultStorageBuffer (writable = false, slotKey = ''): GPUBuffer {
        if (writable) {
            let sink = this._storageWriteSinks.get(slotKey);
            if (!sink) {
                sink = this.device.createBuffer({
                    size: DEFAULT_STORAGE_BUFFER_SIZE,
                    usage: BUF_USAGE_STORAGE,
                    label: `default:storage-write-sink:${slotKey}`,
                });
                this._storageWriteSinks.set(slotKey, sink);
            }
            return sink;
        }
        if (!this._defaultStorageBuffer) {
            this._defaultStorageBuffer = this.device.createBuffer({
                size: DEFAULT_STORAGE_BUFFER_SIZE,
                usage: BUF_USAGE_UNIFORM | BUF_USAGE_STORAGE | BUF_USAGE_COPY_DST,
                label: 'default:storage-buffer',
            });
        }
        return this._defaultStorageBuffer;
    }

    public getDefaultVertexBufferSlice (): WebGPUBufferSlice {
        if (!this._defaultVertexBufferSlice) {
            const buffer = this.device.createBuffer({
                size: 16,
                usage: BUF_USAGE_VERTEX,
                label: 'default:vertex-buffer',
            });
            this._defaultVertexBuffer = buffer;
            this._defaultVertexBufferSlice = { buffer, offset: 0, size: 16 };
        }
        return this._defaultVertexBufferSlice;
    }

    private _defaultFormatForSampleType (sampleType: GPUTextureSampleType, multisampled = false): GPUTextureFormat {
        switch (sampleType) {
        case 'depth': return 'depth24plus';
        case 'sint': return 'rgba8sint';
        case 'uint': return 'rgba8uint';
        case 'unfilterable-float': return multisampled ? 'rgba8unorm' : 'rgba32float';
        case 'float':
        default:
            return 'rgba8unorm';
        }
    }

    // -------------------------------------------------------------------------
    // Draw data extraction (static cached layout vs live dynamic BufferSlice)
    // -------------------------------------------------------------------------

    public extractGraphicsProgram (shader: Shader): WebGPUGraphicsProgramDesc | null {
        const cached = this._graphicsProgramCache.get(shader);
        if (cached) return cached;

        const raw = shader as unknown as NativeGfxShaderShape;
        const stages = raw.gpuShader?.gpuStages;
        if (!stages || stages.length === 0) return null;

        let vertexModule: GPUShaderModule | null = null;
        let vertexEntryPoint: string | undefined;
        let activeAttributes: Map<number, unknown> | undefined;
        let fragmentModule: GPUShaderModule | null = null;
        let fragmentEntryPoint: string | undefined;

        for (let i = 0; i < stages.length; ++i) {
            const st = stages[i];
            if (st.type === ShaderStageFlagBit.VERTEX && st.gpuShader?.module) {
                vertexModule = st.gpuShader.module;
                vertexEntryPoint = st.gpuShader.entryPoint;
                if (st.attrs instanceof Map) activeAttributes = st.attrs;
            } else if (st.type === ShaderStageFlagBit.FRAGMENT && st.gpuShader?.module) {
                fragmentModule = st.gpuShader.module;
                fragmentEntryPoint = st.gpuShader.entryPoint;
            }
        }
        if (!vertexModule) return null;

        const attributes: WebGPUShaderAttribute[] = [];
        for (let i = 0; i < raw.attributes.length; ++i) {
            const attr = raw.attributes[i];
            if (activeAttributes && !activeAttributes.has(attr.location)) continue;
            const fmt = gfxFormatToGPUVertexFormat(attr.format) ?? 'float32x4';
            const byteSize = FormatInfos[attr.format]?.size ?? 16;
            attributes.push({
                name: attr.name,
                location: attr.location,
                format: fmt,
                byteSize,
            });
        }

        const desc: WebGPUGraphicsProgramDesc = {
            vertexModule,
            vertexEntryPoint,
            fragmentModule,
            fragmentEntryPoint,
            attributes,
        };
        this._graphicsProgramCache.set(shader, desc);
        return desc;
    }

    public extractComputeProgram (shader: Shader): WebGPUComputeProgramDesc | null {
        const cached = this._computeProgramCache.get(shader);
        if (cached) return cached;

        const raw = shader as unknown as NativeGfxShaderShape;
        const stages = raw.gpuShader?.gpuStages;
        if (!stages) return null;

        for (let i = 0; i < stages.length; ++i) {
            const st = stages[i];
            if (st.type === ShaderStageFlagBit.COMPUTE && st.gpuShader?.module) {
                const desc: WebGPUComputeProgramDesc = {
                    computeModule: st.gpuShader.module,
                    computeEntryPoint: st.gpuShader.entryPoint,
                };
                this._computeProgramCache.set(shader, desc);
                return desc;
            }
        }
        return null;
    }

    /**
     * Static vertex buffer layout extraction (cached by InputAssembler, attributesHash and stream strides).
     */
    public extractVertexLayouts (ia: InputAssembler): readonly WebGPUVertexStreamLayout[] {
        const hash = ia.attributesHash;
        const vbs = ia.vertexBuffers;
        const cached = this._vertexLayoutCache.get(ia);
        if (cached && cached.hash === hash && stridesMatch(cached.strides, vbs)) {
            return cached.layouts;
        }

        const attrs = ia.attributes;
        const streamCount = vbs.length;
        const streamAttrs: { name: string; offset: number; format: GPUVertexFormat }[][] = [];
        const streamOffsets: number[] = [];
        const streamInstanced: boolean[] = [];

        for (let s = 0; s < streamCount; ++s) {
            streamAttrs.push([]);
            streamOffsets.push(0);
            streamInstanced.push(false);
        }

        for (let i = 0; i < attrs.length; ++i) {
            const attr = attrs[i];
            const stream = attr.stream;
            if (stream < 0 || stream >= streamCount) continue;
            const fmt = gfxFormatToGPUVertexFormat(attr.format) ?? 'float32x4';
            const byteSize = FormatInfos[attr.format]?.size ?? 4;
            streamAttrs[stream].push({
                name: attr.name,
                offset: streamOffsets[stream],
                format: fmt,
            });
            streamOffsets[stream] += byteSize;
            if (attr.isInstanced) streamInstanced[stream] = true;
        }

        const layouts: WebGPUVertexStreamLayout[] = [];
        for (let s = 0; s < streamCount; ++s) {
            const vb = vbs[s];
            const stride = vb && vb.stride > 0 ? vb.stride : streamOffsets[s];
            layouts.push({
                arrayStride: stride,
                stepMode: streamInstanced[s] ? 'instance' : 'vertex',
                attributes: streamAttrs[s],
            });
        }

        this._vertexLayoutCache.set(ia, { hash, strides: vbs.map((buffer) => buffer.stride), layouts });
        return layouts;
    }

    /**
     * Live dynamic draw bindings (never caches native GPUBuffer handles so
     * InstancedBuffer.resize() buffer recreation is always reflected immediately).
     */
    public extractDrawBindings (ia: InputAssembler): WebGPUExtractedDrawBindings {
        const vbs = ia.vertexBuffers;
        const vertexBuffers: (WebGPUBufferSlice | null)[] = new Array(vbs.length);
        for (let i = 0; i < vbs.length; ++i) {
            vertexBuffers[i] = this.unwrapBufferSlice(vbs[i]);
        }

        const ib = ia.indexBuffer;
        const indexBuffer = ib ? this.unwrapBufferSlice(ib) : null;
        const indexFormat: GPUIndexFormat | undefined = ib
            ? (ib.stride === 4 ? 'uint32' : 'uint16')
            : undefined;
        const indirectBuffer = ia.indirectBuffer ? this.unwrapBufferSlice(ia.indirectBuffer) : null;

        const di = ia.drawInfo;
        return {
            vertexBuffers,
            indexBuffer,
            indexFormat,
            indirectBuffer,
            drawInfo: {
                vertexCount: di.vertexCount,
                firstVertex: di.firstVertex,
                indexCount: di.indexCount,
                firstIndex: di.firstIndex,
                vertexOffset: di.vertexOffset,
                instanceCount: di.instanceCount > 0 ? di.instanceCount : 1,
                firstInstance: di.firstInstance,
            },
        };
    }

    public extractRenderState (pass: Pass, indexFormat?: GPUIndexFormat): WebGPUExtractedRenderState {
        const rs = pass.rasterizerState;
        const dss = pass.depthStencilState;
        const bs = pass.blendState;
        const topology = gfxPrimitiveToGPUTopology(pass.primitive);
        const isStrip = topology === 'line-strip' || topology === 'triangle-strip';

        let needsBlendColor = false;
        const blendTargets: WebGPUBlendTargetDesc[] = [];
        for (let i = 0; i < bs.targets.length; ++i) {
            const t = bs.targets[i];
            if (t.blend && (
                usesConstantBlendFactor(t.blendSrc)
                || usesConstantBlendFactor(t.blendDst)
                || usesConstantBlendFactor(t.blendSrcAlpha)
                || usesConstantBlendFactor(t.blendDstAlpha)
            )) {
                needsBlendColor = true;
            }
            blendTargets.push({
                blend: !!t.blend,
                writeMask: t.blendColorMask & 0xF,
                srcColor: gfxBlendFactorToGPU(t.blendSrc),
                dstColor: gfxBlendFactorToGPU(t.blendDst),
                colorOp: gfxBlendOpToGPU(t.blendEq),
                srcAlpha: gfxBlendFactorToGPU(t.blendSrcAlpha),
                dstAlpha: gfxBlendFactorToGPU(t.blendDstAlpha),
                alphaOp: gfxBlendOpToGPU(t.blendAlphaEq),
            });
        }

        const depthBiasEnabled = !!rs.depthBiasEnabled;
        const backOnly = !dss.stencilTestFront && dss.stencilTestBack;
        const state: WebGPURenderStateDesc = {
            topology,
            stripIndexFormat: isStrip ? indexFormat : undefined,
            frontFace: rs.isFrontFaceCCW ? 'ccw' : 'cw',
            cullMode: gfxCullModeToGPU(rs.cullMode),
            depthTest: !!dss.depthTest,
            depthWrite: !!dss.depthWrite,
            depthCompare: gfxCompareToGPUCompare(dss.depthFunc),
            depthBias: depthBiasEnabled ? rs.depthBias : 0,
            depthBiasSlopeScale: depthBiasEnabled ? rs.depthBiasSlop : 0,
            depthBiasClamp: depthBiasEnabled ? rs.depthBiasClamp : 0,
            stencilTestFront: !!dss.stencilTestFront,
            stencilFront: dss.stencilTestFront ? {
                compare: gfxCompareToGPUCompare(dss.stencilFuncFront),
                failOp: gfxStencilOpToGPU(dss.stencilFailOpFront),
                depthFailOp: gfxStencilOpToGPU(dss.stencilZFailOpFront),
                passOp: gfxStencilOpToGPU(dss.stencilPassOpFront),
            } : undefined,
            stencilTestBack: !!dss.stencilTestBack,
            stencilBack: dss.stencilTestBack ? {
                compare: gfxCompareToGPUCompare(dss.stencilFuncBack),
                failOp: gfxStencilOpToGPU(dss.stencilFailOpBack),
                depthFailOp: gfxStencilOpToGPU(dss.stencilZFailOpBack),
                passOp: gfxStencilOpToGPU(dss.stencilPassOpBack),
            } : undefined,
            stencilReadMask: (backOnly ? dss.stencilReadMaskBack : dss.stencilReadMaskFront) & 0xFF,
            stencilWriteMask: (backOnly ? dss.stencilWriteMaskBack : dss.stencilWriteMaskFront) & 0xFF,
            stencilRef: (backOnly ? dss.stencilRefBack : dss.stencilRefFront) & 0xFF,
            blendTargets,
            alphaToCoverageEnabled: !!bs.isA2C,
        };

        const bc = bs.blendColor;
        const blendColor: readonly [number, number, number, number] | null = needsBlendColor
            ? [bc.x, bc.y, bc.z, bc.w]
            : null;

        return { state, blendColor };
    }

    // -------------------------------------------------------------------------
    // Cleanup
    // -------------------------------------------------------------------------

    public release (): void {
        for (const tex of this._defaultTextures.values()) {
            tex.destroy();
        }
        this._defaultTextures.clear();
        this._defaultViews.clear();
        if (this._defaultStorageBuffer) {
            this._defaultStorageBuffer.destroy();
            this._defaultStorageBuffer = null;
        }
        for (const sink of this._storageWriteSinks.values()) sink.destroy();
        this._storageWriteSinks.clear();
        if (this._defaultVertexBuffer) {
            this._defaultVertexBuffer.destroy();
            this._defaultVertexBuffer = null;
            this._defaultVertexBufferSlice = null;
        }
        this._bglCache.clear();
        this._pureLocalBindGroups.clear();
        this._dsBindGroupCache = new WeakMap();
        this._fallbackBindGroups.clear();
        this._emptyBindGroup = null;
        this._standaloneViews?.release();
        this._standaloneViews = null;
        this._pipelineLayoutCache.clear();
        this._programLayouts.clear();
        this._programLayoutsWithOverrides.clear();
        this._samplerPool.clear();
        this._unwrappedTextureViews = new WeakMap();
        this._emptySetInfo = null;
        this._resourceTable = null;
        this._localPool = null;
    }
}
