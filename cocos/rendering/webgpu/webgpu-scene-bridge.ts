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

const INVALID_ID = 0xFFFFFFFF;
const DEFAULT_STORAGE_BUFFER_SIZE = 256;
const TEX_USAGE_SAMPLED = 0x04;
const TEX_USAGE_STORAGE = 0x08;
const TEX_USAGE_RENDER_ATTACHMENT = 0x10;
const BUF_USAGE_COPY_DST = 0x08;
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

interface NativeGfxSamplerShape {
    readonly info?: SamplerInfo;
    readonly samplerInfo?: SamplerInfo;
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
    readonly layouts: readonly WebGPUVertexStreamLayout[];
}

function isGPUTextureLike (val: unknown): val is GPUTexture {
    return typeof val === 'object' && val !== null && typeof (val as GPUTexture).createView === 'function';
}

function isGPUBufferLike (val: unknown): val is GPUBuffer {
    return typeof val === 'object' && val !== null && typeof (val as GPUBuffer).destroy === 'function'
        && !('createView' in val);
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
    private readonly _layoutGraph: LayoutGraphData;
    private readonly _resourceGraph: ResourceGraph;
    private readonly _samplerBindingOffset: number;
    private _resourceTable: WebGPUResourceTable | null = null;
    private _standaloneViews: WebGPUResourceTable | null = null;

    private readonly _uids = new WeakMap<object, number>();
    private _nextUID = 1;
    private _serial = 0;

    private _emptyBGL: GPUBindGroupLayout | null = null;
    private _emptyBindGroup: GPUBindGroup | null = null;
    private readonly _layoutEntries = new Map<GPUBindGroupLayout, GPUBindGroupLayoutEntry[]>();
    private readonly _layoutDynamicCounts = new Map<GPUBindGroupLayout, number>();
    private readonly _samplerGfxBindings = new WeakMap<GPUBindGroupLayoutEntry, number>();
    private readonly _bindGroups = new Map<string, { group: GPUBindGroup; uids: number[]; lastSerial: number }>();
    private readonly _bgEntriesScratch: GPUBindGroupEntry[] = [];
    private readonly _bgUidsScratch: number[] = [];
    private readonly _bglCache = new Map<string, GPUBindGroupLayout>();
    private readonly _pipelineLayoutCache = new Map<string, GPUPipelineLayout>();
    private readonly _samplerPool = new Map<string, GPUSampler>();

    private readonly _defaultTextures = new Map<string, GPUTexture>();
    private readonly _defaultViews = new Map<string, GPUTextureView>();
    private _defaultStorageBuffer: GPUBuffer | null = null;

    private readonly _externalTrackedTextures = new Map<string, GPUTexture>();
    private readonly _graphicsProgramCache = new WeakMap<object, WebGPUGraphicsProgramDesc>();
    private readonly _computeProgramCache = new WeakMap<object, WebGPUComputeProgramDesc>();
    private readonly _vertexLayoutCache = new WeakMap<object, CachedVertexLayout>();

    constructor (init: WebGPUSceneBridgeInit) {
        this.device = init.device;
        this._context = init.context ?? null;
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
            layoutGraph,
            resourceGraph,
            samplerBindingOffset,
        });
    }

    public attachResourceTable (table: WebGPUResourceTable): void {
        this._resourceTable = table;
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
        for (const [key, entry] of this._bindGroups) {
            if (entry.lastSerial < cutoff) {
                this._bindGroups.delete(key);
            }
        }
        this._standaloneViews?.endFrameSweep(maxIdleFrames);
    }

    // -------------------------------------------------------------------------
    // Per-node external texture imports (Swapchain color, Swapchain depth, External)
    // -------------------------------------------------------------------------

    public importSwapchainColor (name: string): GPUTexture | null {
        if (!this._context || !this._resourceTable) return null;
        const currTex = this._context.getCurrentTexture();
        if (!currTex) return null;
        this._importAndTrackExternal(name, currTex);
        return currTex;
    }

    public importSwapchainDepth (name: string, swapchain: Swapchain): GPUTexture | null {
        if (!this._resourceTable) return null;
        const depthTex = this.unwrapTexture(swapchain.depthStencilTexture);
        if (!depthTex) return null;
        this._importAndTrackExternal(name, depthTex);
        return depthTex;
    }

    public importExternalTexture (name: string, gfxTexture: Texture | GPUTexture): GPUTexture | null {
        if (!this._resourceTable) return null;
        const nativeTex = this.unwrapTexture(gfxTexture);
        if (!nativeTex) return null;
        this._importAndTrackExternal(name, nativeTex);
        return nativeTex;
    }

    private _importAndTrackExternal (name: string, currTex: GPUTexture): void {
        const table = this._resourceTable!;
        const prevTex = this._externalTrackedTextures.get(name);
        if (prevTex && prevTex !== currTex) {
            table.invalidateExternalTexture(name, prevTex);
        }
        table.importTexture(name, currTex);
        this._externalTrackedTextures.set(name, currTex);
    }

    // -------------------------------------------------------------------------
    // Native 4-Set GPUBindGroupLayout & GPUPipelineLayout construction
    // -------------------------------------------------------------------------

    public getEmptyBindGroupLayout (): GPUBindGroupLayout {
        if (!this._emptyBGL) {
            this._emptyBGL = this.device.createBindGroupLayout({ entries: [] });
        }
        return this._emptyBGL;
    }

    public getBindGroupLayout (
        layoutID: number,
        frequency: UpdateFrequency,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroupLayout | null {
        if (layoutID === INVALID_ID) return null;
        const setData = this._layoutGraph.getLayout(layoutID).getSet(frequency);
        if (!setData) return null;
        return this._getOrCreateBGLFromSetData(
            setData,
            storageFormatOverrides,
            samplingOverrides,
        );
    }

    public getPipelineLayout (
        phaseID: number,
        programName: string,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: ReadonlyMap<UpdateFrequency, WebGPUTextureSamplingOverrides>,
    ): GPUPipelineLayout {
        const lg = this._layoutGraph;
        const empty = this.getEmptyBindGroupLayout();

        // Set 0: PER_PASS from parent subpass/pass (fallback to phase itself)
        let set0 = empty;
        let set1 = empty;
        let set2 = empty;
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

            set1 = this._programBGL(
                phaseID, programName, UpdateFrequency.PER_BATCH, storageFormatOverrides, samplingOverrides?.get(UpdateFrequency.PER_BATCH),
            );
            set2 = this._programBGL(
                phaseID, programName, UpdateFrequency.PER_INSTANCE, storageFormatOverrides, samplingOverrides?.get(UpdateFrequency.PER_INSTANCE),
            );
        }

        const key = `${this.uidOf(set0)}|${this.uidOf(set1)}|${this.uidOf(set2)}|${this.uidOf(set3)}`;
        let pl = this._pipelineLayoutCache.get(key);
        if (!pl) {
            pl = this.device.createPipelineLayout({
                bindGroupLayouts: [set0, set1, set2, set3],
            });
            this._pipelineLayoutCache.set(key, pl);
        }
        return pl;
    }

    private _programBGL (
        phaseID: number, programName: string, frequency: UpdateFrequency, overrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroupLayout {
        if (phaseID === INVALID_ID) return this.getEmptyBindGroupLayout();
        const lg = this._layoutGraph;
        let setData: DescriptorSetData | undefined;
        if (lg.h(LayoutGraphDataValue.RenderPhase, phaseID)) {
            const phase = lg.value(LayoutGraphDataValue.RenderPhase, phaseID);
            const index = phase.shaderIndex.get(programName);
            if (index !== undefined) setData = phase.shaderPrograms[index]?.layout.getSet(frequency);
        }
        setData ??= lg.getLayout(phaseID).getSet(frequency);
        return setData ? this._getOrCreateBGLFromSetData(setData, overrides, samplingOverrides) : this.getEmptyBindGroupLayout();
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
        const layout = this._programBGL(phaseID, programName, frequency, storageFormatOverrides, samplingOverrides);
        return this._layoutDynamicCounts.get(layout) ?? 0;
    }

    public extractBindGroup (
        phaseID: number, programName: string, frequency: UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE,
        descriptorSet?: DescriptorSet | null, storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroup {
        const layout = this._programBGL(phaseID, programName, frequency, storageFormatOverrides, samplingOverrides);
        if (layout === this.getEmptyBindGroupLayout()) return this.getEmptyBindGroup();
        const entries = this._bgEntriesScratch;
        const uids = this._bgUidsScratch;
        entries.length = 0;
        uids.length = 0;
        let key = String(this.uidOf(layout));
        for (const slot of this._layoutEntries.get(layout)!) {
            const { binding } = slot;
            let resource: GPUBindingResource;
            let uid: number;
            if (slot.buffer) {
                const slice = this.unwrapBufferSlice(descriptorSet?.getBuffer(binding));
                const buffer = slice?.buffer ?? this.getDefaultStorageBuffer();
                const offset = slice?.offset ?? 0;
                let size = (slice && slice.size > 0) ? slice.size : Math.max(0, buffer.size - offset);
                if (slot.buffer.type === 'uniform') size = Math.min(size, this.device.limits?.maxUniformBufferBindingSize ?? 65536);
                resource = { buffer, offset, size };
                uid = this.uidOf(buffer);
                key += `:${offset}:${size}`;
            } else if (slot.sampler) {
                const sampler = descriptorSet?.getSampler(this._samplerGfxBindings.get(slot) ?? binding);
                const options = slot.sampler.type === 'comparison' ? SAMPLER_OPT_COMPARISON
                    : slot.sampler.type === 'non-filtering' ? SAMPLER_OPT_NON_FILTERING : SAMPLER_OPT_DEFAULT;
                resource = (sampler && this.unwrapSampler(sampler, options)) ?? this.getDefaultSampler(options);
                uid = this.uidOf(resource);
            } else {
                const tex = descriptorSet?.getTexture(binding);
                const dimension = (slot.storageTexture ?? slot.texture)!.viewDimension!;
                const role = slot.storageTexture ? 'storage' : 'sampled';
                resource = (tex && this.unwrapTextureView(tex, { role, dimension })) ?? this.getDefaultTextureView({
                    dimension, sampleType: slot.texture?.sampleType, multisampled: slot.texture?.multisampled, storageFormat: slot.storageTexture?.format,
                });
                uid = this.uidOf(resource);
            }
            entries.push({ binding, resource });
            uids.push(uid);
            key += `|${uid}`;
        }
        const cached = this._bindGroups.get(key);
        if (cached) {
            cached.lastSerial = this._serial;
            entries.length = 0;
            uids.length = 0;
            return cached.group;
        }
        const group = this.device.createBindGroup({ layout, entries });
        this._bindGroups.set(key, { group, uids: uids.slice(), lastSerial: this._serial });
        entries.length = 0;
        uids.length = 0;
        return group;
    }

    public onResourceEvict (uid: number): void {
        for (const [key, entry] of this._bindGroups) if (entry.uids.includes(uid)) this._bindGroups.delete(key);
    }

    private _getOrCreateBGLFromSetData (
        setData: DescriptorSetData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroupLayout {
        let key = String(this.uidOf(setData));
        if (storageFormatOverrides && storageFormatOverrides.size > 0) {
            const parts: string[] = [key];
            const sorted = Array.from(storageFormatOverrides.entries()).sort((a, b) => a[0] - b[0]);
            for (const [b, fmt] of sorted) parts.push(`${b}=${fmt}`);
            key = parts.join('|');
        }
        if (samplingOverrides?.size) key += `;${textureSamplingOverridesKey(samplingOverrides)}`;
        let bgl = this._bglCache.get(key);
        if (!bgl) {
            const entries = this._buildBGLEntries(setData.descriptorSetLayoutData, storageFormatOverrides, samplingOverrides);
            bgl = entries.length === 0
                ? this.getEmptyBindGroupLayout()
                : this.device.createBindGroupLayout({ entries });
            this._bglCache.set(key, bgl);
            this._layoutEntries.set(bgl, entries);
            let dynCount = 0;
            for (let i = 0; i < entries.length; ++i) {
                if (entries[i].buffer?.hasDynamicOffset) ++dynCount;
            }
            this._layoutDynamicCounts.set(bgl, dynCount);
        }
        return bgl;
    }

    private _buildBGLEntries (
        layoutData: DescriptorSetLayoutData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
        samplingOverrides?: WebGPUTextureSamplingOverrides,
    ): GPUBindGroupLayoutEntry[] {
        const entries: GPUBindGroupLayoutEntry[] = [];
        const { descriptorBlocks, bindingMap } = layoutData;
        for (const block of descriptorBlocks) {
            const visibility = gfxStageToGPUShaderStage(block.visibility);
            for (let i = 0; i < block.descriptors.length; ++i) {
                const desc = block.descriptors[i];
                const binding = bindingMap.get(desc.descriptorID) ?? (block.offset + i);
                switch (block.type) {
                case DescriptorTypeOrder.UNIFORM_BUFFER:
                    entries.push({ binding, visibility, buffer: { type: 'uniform', hasDynamicOffset: false } });
                    break;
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
        return entries;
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
        if (!this._resourceTable) return null;
        const buf = this._resourceTable.getBuffer(name);
        if (!buf) return null;
        return { buffer: buf, offset: 0, size: this._resourceTable.getBufferLogicalSize(name)! };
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
        const format = vi && gfxFormatToGPUTextureFormat(vi.format);
        const combined = format === 'depth24plus-stencil8' || format === 'depth32float-stencil8';
        let table = this._resourceTable;
        if (!table) {
            if (!this._standaloneViews) {
                this._standaloneViews = new WebGPUResourceTable(this);
                this._standaloneViews.beginFrame(this._serial);
                this._standaloneViews.onViewEvict = (_v, uid): void => this.onResourceEvict(uid);
            }
            table = this._standaloneViews;
        }
        return table.getTextureView(nativeTex, {
            ...options, role,
            dimension: options?.dimension ?? (type === undefined ? undefined : gfxTextureTypeToGPUViewDimension(type)),
            format: options?.format ?? (role === 'sampled' && combined ? undefined : format ?? undefined),
            baseMipLevel: options?.baseMipLevel ?? vi?.baseLevel,
            mipLevelCount: role === 'storage' ? 1 : options?.mipLevelCount ?? vi?.levelCount,
            baseArrayLayer: options?.baseArrayLayer ?? vi?.baseLayer,
            arrayLayerCount: options?.arrayLayerCount ?? vi?.layerCount,
        });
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
        const compare: GPUCompareFunction | undefined = comparison
            ? gfxCompareToGPUCompare(info.cmpFunc === ComparisonFunc.ALWAYS ? ComparisonFunc.LESS_EQUAL : info.cmpFunc)
            : undefined;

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
        const info = raw.samplerInfo ?? raw.info;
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
        const key = `${dimension}|${format}|${sampleCount}|${usage}`;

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
        return this.getOrCreateSampler(DEFAULT_SAMPLER_INFO, options);
    }

    public getDefaultStorageBuffer (): GPUBuffer {
        if (!this._defaultStorageBuffer) {
            this._defaultStorageBuffer = this.device.createBuffer({
                size: DEFAULT_STORAGE_BUFFER_SIZE,
                usage: BUF_USAGE_UNIFORM | BUF_USAGE_STORAGE | BUF_USAGE_COPY_DST,
                label: 'default:storage-buffer',
            });
        }
        return this._defaultStorageBuffer;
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
     * Static vertex buffer layout extraction (cached by InputAssembler + attributesHash).
     */
    public extractVertexLayouts (ia: InputAssembler): readonly WebGPUVertexStreamLayout[] {
        const hash = ia.attributesHash;
        const cached = this._vertexLayoutCache.get(ia);
        if (cached && cached.hash === hash) {
            return cached.layouts;
        }

        const vbs = ia.vertexBuffers;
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

        this._vertexLayoutCache.set(ia, { hash, layouts });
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
        const rs = pass.rasterizerState as Pass['rasterizerState'] & { readonly isDepthBias?: boolean | number };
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

        const depthBiasEnabled = rs.isDepthBias !== 0 && rs.isDepthBias !== false;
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
        this._bglCache.clear();
        this._layoutEntries.clear();
        this._layoutDynamicCounts.clear();
        this._bindGroups.clear();
        this._emptyBindGroup = null;
        this._standaloneViews?.release();
        this._standaloneViews = null;
        this._pipelineLayoutCache.clear();
        this._samplerPool.clear();
        this._externalTrackedTextures.clear();
        this._emptyBGL = null;
        this._resourceTable = null;
    }
}
