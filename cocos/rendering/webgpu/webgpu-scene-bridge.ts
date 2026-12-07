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
    SampleType,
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
import { getWebGPUResourceEpoch } from '../../gfx/webgpu/define';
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
    gfxSampleTypeToGPU,
    gfxStageToGPUShaderStage,
    gfxStencilOpToGPU,
    gfxTextureTypeToGPUViewDimension,
    gfxViewDimensionToGPU,
    usesConstantBlendFactor,
} from './webgpu-format-utils';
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
const SAMPLER_OPT_COMPARISON_NON_FILTERING: WebGPUSamplerBindingOptions = { comparison: true, nonFiltering: true };

export interface WebGPUSceneBridgeInit {
    readonly device: GPUDevice;
    readonly context?: GPUCanvasContext | null;
    readonly layoutGraph: LayoutGraphData;
    readonly resourceGraph: ResourceGraph;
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
export interface CompiledSlotMeta {
    readonly kind: 0 | 1 | 2; // 0=buffer, 1=sampler, 2=texture
    readonly binding: number;
    readonly gfxBinding: number;
    readonly isUniform: boolean;
    readonly samplerOptions?: WebGPUSamplerBindingOptions;
    readonly viewRole?: 'sampled' | 'storage';
    readonly viewDimension?: GPUTextureViewDimension;
    readonly sampleType?: GPUTextureSampleType;
    readonly multisampled?: boolean;
    readonly storageFormat?: GPUTextureFormat;
}

export interface WebGPUProgramLayoutInfo {
    readonly programData: object | undefined;
    readonly pipelineLayout: GPUPipelineLayout;
    readonly bgl1: GPUBindGroupLayout;
    readonly bgl2: GPUBindGroupLayout;
    readonly dynCount1: number;
    readonly dynCount2: number;
    readonly slots1: readonly CompiledSlotMeta[] | null;
    readonly slots2: readonly CompiledSlotMeta[] | null;
}

interface FastBindGroupRecord {
    bgl: GPUBindGroupLayout;
    group: GPUBindGroup;
    cacheEntry: { group: GPUBindGroup; uids: number[]; lastSerial: number };
    evictEpoch: number;
    dsVersion: number;
    resEpoch: number;
    refs: (object | number | string | boolean | null | undefined)[];
    extra?: Map<GPUBindGroupLayout, FastBindGroupRecord>;
}

export class WebGPUSceneBridge
    implements IWebGPUResourceHost, IWebGPUPipelineHost, IWebGPUBindingHost {
    public readonly device: GPUDevice;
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
    private readonly _compiledSlots = new Map<GPUBindGroupLayout, CompiledSlotMeta[]>();
    private readonly _layoutDynamicCounts = new Map<GPUBindGroupLayout, number>();
    private readonly _samplerGfxBindings = new WeakMap<GPUBindGroupLayoutEntry, number>();
    private readonly _bindGroups = new Map<string, { group: GPUBindGroup; uids: number[]; lastSerial: number }>();
    private _dsFastBindGroups = new WeakMap<DescriptorSet, FastBindGroupRecord>();
    private _evictEpoch = 0;
    private readonly _programLayoutCache = new Map<number, Map<string, WebGPUProgramLayoutInfo>>();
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
        this.float32Filterable = init.float32Filterable
            ?? (typeof init.device.features?.has === 'function' ? init.device.features.has('float32-filterable') : true);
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
    }

    public get serial (): number {
        return this._serial;
    }

    public get evictEpoch (): number {
        return this._evictEpoch;
    }

    public endFrameSweep (maxIdleFrames = DEFAULT_PASS_BINDING_IDLE_FRAMES): void {
        if (maxIdleFrames > 0 && this._bindGroups.size > 4096 && (this._serial & 31) !== 0) {
            this._standaloneViews?.endFrameSweep(maxIdleFrames);
            return;
        }
        const cutoff = this._serial - maxIdleFrames;
        let evicted = false;
        for (const [key, entry] of this._bindGroups) {
            if (entry.lastSerial < cutoff) {
                this._bindGroups.delete(key);
                evicted = true;
            }
        }
        if (evicted) ++this._evictEpoch;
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
    ): GPUBindGroupLayout | null {
        if (layoutID === INVALID_ID) return null;
        const setData = this._layoutGraph.getLayout(layoutID).getSet(frequency);
        if (!setData) return null;
        return this._getOrCreateBGLFromSetData(
            setData,
            storageFormatOverrides,
        );
    }

    public getProgramLayoutInfo (phaseID: number, programName: string): WebGPUProgramLayoutInfo {
        const lg = this._layoutGraph;
        let currentProgramData: object | undefined;
        if (phaseID !== INVALID_ID && lg.h(LayoutGraphDataValue.RenderPhase, phaseID)) {
            const phase = lg.value(LayoutGraphDataValue.RenderPhase, phaseID);
            const index = phase.shaderIndex.get(programName);
            if (index !== undefined) currentProgramData = phase.shaderPrograms[index];
        }
        let byProg = this._programLayoutCache.get(phaseID);
        if (byProg) {
            const cached = byProg.get(programName);
            if (cached && cached.programData === currentProgramData) return cached;
        } else {
            byProg = new Map();
            this._programLayoutCache.set(phaseID, byProg);
        }
        const empty = this.getEmptyBindGroupLayout();
        let set0 = empty;
        let set1 = empty;
        let set2 = empty;
        let set3 = empty;
        if (phaseID !== INVALID_ID) {
            const parentID = lg.getParent(phaseID);
            if (parentID !== INVALID_ID) {
                set0 = this.getBindGroupLayout(parentID, UpdateFrequency.PER_PASS) ?? empty;
            }
            if (set0 === empty) {
                set0 = this.getBindGroupLayout(phaseID, UpdateFrequency.PER_PASS) ?? empty;
            }
            set3 = this.getBindGroupLayout(phaseID, UpdateFrequency.PER_PHASE) ?? empty;
            set1 = this._programBGL(phaseID, programName, UpdateFrequency.PER_BATCH);
            set2 = this._programBGL(phaseID, programName, UpdateFrequency.PER_INSTANCE);
        }
        const key = `${this.uidOf(set0)}|${this.uidOf(set1)}|${this.uidOf(set2)}|${this.uidOf(set3)}`;
        let pl = this._pipelineLayoutCache.get(key);
        if (!pl) {
            pl = this.device.createPipelineLayout({
                bindGroupLayouts: [set0, set1, set2, set3],
            });
            this._pipelineLayoutCache.set(key, pl);
        }
        const rec: WebGPUProgramLayoutInfo = {
            programData: currentProgramData,
            pipelineLayout: pl,
            bgl1: set1,
            bgl2: set2,
            dynCount1: this._layoutDynamicCounts.get(set1) ?? 0,
            dynCount2: this._layoutDynamicCounts.get(set2) ?? 0,
            slots1: set1 === empty ? null : (this._compiledSlots.get(set1) ?? null),
            slots2: set2 === empty ? null : (this._compiledSlots.get(set2) ?? null),
        };
        byProg.set(programName, rec);
        return rec;
    }

    public getPipelineLayout (
        phaseID: number,
        programName: string,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
    ): GPUPipelineLayout {
        if (!storageFormatOverrides || storageFormatOverrides.size === 0) {
            return this.getProgramLayoutInfo(phaseID, programName).pipelineLayout;
        }
        const lg = this._layoutGraph;
        const empty = this.getEmptyBindGroupLayout();

        // Set 0: PER_PASS from parent subpass/pass (fallback to phase itself)
        let set0 = empty;
        let set1 = empty;
        let set2 = empty;
        let set3 = empty;

        if (phaseID !== INVALID_ID) {
            const parentID = lg.getParent(phaseID);
            if (parentID !== INVALID_ID) {
                set0 = this.getBindGroupLayout(parentID, UpdateFrequency.PER_PASS, storageFormatOverrides) ?? empty;
            }
            if (set0 === empty) {
                set0 = this.getBindGroupLayout(phaseID, UpdateFrequency.PER_PASS, storageFormatOverrides) ?? empty;
            }

            // Set 3: PER_PHASE from phase
            set3 = this.getBindGroupLayout(phaseID, UpdateFrequency.PER_PHASE, storageFormatOverrides) ?? empty;

            set1 = this._programBGL(phaseID, programName, UpdateFrequency.PER_BATCH, storageFormatOverrides);
            set2 = this._programBGL(phaseID, programName, UpdateFrequency.PER_INSTANCE, storageFormatOverrides);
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
        return setData ? this._getOrCreateBGLFromSetData(setData, overrides) : this.getEmptyBindGroupLayout();
    }

    public getEmptyBindGroup (): GPUBindGroup {
        return this._emptyBindGroup ??= this.device.createBindGroup({ layout: this.getEmptyBindGroupLayout(), entries: [] });
    }

    public getProgramDynamicOffsetCount (
        phaseID: number,
        programName: string,
        frequency: UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
    ): number {
        if (!storageFormatOverrides || storageFormatOverrides.size === 0) {
            const rec = this.getProgramLayoutInfo(phaseID, programName);
            return frequency === UpdateFrequency.PER_BATCH ? rec.dynCount1 : rec.dynCount2;
        }
        const layout = this._programBGL(phaseID, programName, frequency, storageFormatOverrides);
        return this._layoutDynamicCounts.get(layout) ?? 0;
    }

    public extractBindGroupFastWithEntry (
        layout: GPUBindGroupLayout,
        layoutSlots: readonly CompiledSlotMeta[] | null,
        descriptorSet?: DescriptorSet | null,
    ): { group: GPUBindGroup; cacheEntry: { lastSerial: number } | null } {
        if (!layoutSlots) return { group: this.getEmptyBindGroup(), cacheEntry: null };
        const group = this._extractBindGroupWithLayout(layout, layoutSlots, descriptorSet, true);
        const head = descriptorSet ? this._dsFastBindGroups.get(descriptorSet) : undefined;
        const fast = head ? (head.bgl === layout ? head : head.extra?.get(layout)) : undefined;
        return { group, cacheEntry: fast?.cacheEntry ?? null };
    }

    public extractBindGroupFast (
        layout: GPUBindGroupLayout,
        layoutSlots: readonly CompiledSlotMeta[] | null,
        descriptorSet?: DescriptorSet | null,
    ): GPUBindGroup {
        if (!layoutSlots) return this.getEmptyBindGroup();
        return this._extractBindGroupWithLayout(layout, layoutSlots, descriptorSet, true);
    }

    public extractBindGroup (
        phaseID: number, programName: string, frequency: UpdateFrequency.PER_BATCH | UpdateFrequency.PER_INSTANCE,
        descriptorSet?: DescriptorSet | null, storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
    ): GPUBindGroup {
        const noOverrides = !storageFormatOverrides || storageFormatOverrides.size === 0;
        let layout: GPUBindGroupLayout;
        let layoutSlots: readonly CompiledSlotMeta[] | null;
        if (noOverrides) {
            const rec = this.getProgramLayoutInfo(phaseID, programName);
            layout = frequency === UpdateFrequency.PER_BATCH ? rec.bgl1 : rec.bgl2;
            layoutSlots = frequency === UpdateFrequency.PER_BATCH ? rec.slots1 : rec.slots2;
        } else {
            layout = this._programBGL(phaseID, programName, frequency, storageFormatOverrides);
            layoutSlots = layout === this.getEmptyBindGroupLayout() ? null : (this._compiledSlots.get(layout) ?? null);
        }
        if (!layoutSlots) return this.getEmptyBindGroup();
        return this._extractBindGroupWithLayout(layout, layoutSlots, descriptorSet, noOverrides);
    }

    private _extractBindGroupWithLayout (
        layout: GPUBindGroupLayout,
        layoutSlots: readonly CompiledSlotMeta[],
        descriptorSet: DescriptorSet | null | undefined,
        useFastCache: boolean,
    ): GPUBindGroup {
        const dsVer = descriptorSet ? (descriptorSet as unknown as { bindingVersion?: number }).bindingVersion : undefined;
        const resEpoch = getWebGPUResourceEpoch();
        if (descriptorSet && useFastCache) {
            const head = this._dsFastBindGroups.get(descriptorSet);
            const fast = head ? (head.bgl === layout ? head : head.extra?.get(layout)) : undefined;
            if (fast && fast.evictEpoch === this._evictEpoch) {
                if (dsVer !== undefined && fast.dsVersion === dsVer && fast.resEpoch === resEpoch) {
                    fast.cacheEntry.lastSerial = this._serial;
                    return fast.group;
                }
                const refs = fast.refs;
                let match = true;
                let r = 0;
                for (let i = 0; i < layoutSlots.length; ++i) {
                    const slot = layoutSlots[i];
                    if (slot.kind === 0) {
                        const raw = descriptorSet.getBuffer(slot.binding) as unknown as NativeGfxBufferShape | null | undefined;
                        const inner = raw?.gpuBuffer;
                        const nativeBuf = inner?.gpuBuffer ?? (!raw || 'gpuBuffer' in raw ? null : raw);
                        const off = inner?.gpuOffset ?? 0;
                        const sz = inner?.size ?? raw?.size ?? (nativeBuf ? (nativeBuf as GPUBuffer).size : 0);
                        if (refs[r] !== nativeBuf || refs[r + 1] !== off || refs[r + 2] !== sz) {
                            match = false;
                            break;
                        }
                        r += 3;
                    } else if (slot.kind === 1) {
                        const sampler = descriptorSet.getSampler(slot.gfxBinding) as unknown as {
                            samplerInfo?: Readonly<SamplerInfo>;
                            info?: Readonly<SamplerInfo>;
                        } | null | undefined;
                        const info = sampler?.samplerInfo ?? sampler?.info;
                        if (refs[r] !== sampler
                            || refs[r + 1] !== info?.minFilter
                            || refs[r + 2] !== info?.magFilter
                            || refs[r + 3] !== info?.mipFilter
                            || refs[r + 4] !== info?.addressU
                            || refs[r + 5] !== info?.addressV
                            || refs[r + 6] !== info?.addressW
                            || refs[r + 7] !== info?.maxAnisotropy
                            || refs[r + 8] !== info?.cmpFunc) {
                            match = false;
                            break;
                        }
                        r += 9;
                    } else {
                        const tex = descriptorSet.getTexture(slot.binding) as unknown as NativeGfxTextureShape | null | undefined;
                        const nativeTex = tex ? this.unwrapTexture(tex) : null;
                        const vi = tex && (tex.isTextureView === true || !tex.info) ? tex.viewInfo : undefined;
                        if (refs[r] !== tex
                            || refs[r + 1] !== nativeTex
                            || refs[r + 2] !== vi?.format
                            || refs[r + 3] !== vi?.baseLevel
                            || refs[r + 4] !== vi?.levelCount
                            || refs[r + 5] !== vi?.baseLayer
                            || refs[r + 6] !== vi?.layerCount
                            || refs[r + 7] !== (vi?.type ?? vi?.textureType)) {
                            match = false;
                            break;
                        }
                        r += 8;
                    }
                }
                if (match) {
                    if (dsVer !== undefined) {
                        fast.dsVersion = dsVer;
                        fast.resEpoch = resEpoch;
                    }
                    fast.cacheEntry.lastSerial = this._serial;
                    return fast.group;
                }
            }
        }

        const entries = this._bgEntriesScratch;
        const uids = this._bgUidsScratch;
        entries.length = 0;
        uids.length = 0;
        const snapshotRefs: (object | number | string | boolean | null | undefined)[] | null = (descriptorSet && useFastCache) ? [] : null;
        let key = String(this.uidOf(layout));
        for (let i = 0; i < layoutSlots.length; ++i) {
            const slot = layoutSlots[i];
            const { binding } = slot;
            let resource: GPUBindingResource;
            let uid: number;
            if (slot.kind === 0) {
                const rawBuf = descriptorSet?.getBuffer(binding);
                const slice = this.unwrapBufferSlice(rawBuf);
                const buffer = slice?.buffer ?? this.getDefaultStorageBuffer();
                const offset = slice?.offset ?? 0;
                let size = (slice && slice.size > 0) ? slice.size : Math.max(0, buffer.size - offset);
                if (slot.isUniform) size = Math.min(size, this.device.limits?.maxUniformBufferBindingSize ?? 65536);
                resource = { buffer, offset, size };
                uid = this.uidOf(buffer);
                key += `:${offset}:${size}`;
                if (snapshotRefs) {
                    const raw = rawBuf as unknown as NativeGfxBufferShape | null | undefined;
                    const inner = raw?.gpuBuffer;
                    const nativeBuf = inner?.gpuBuffer ?? (!raw || 'gpuBuffer' in raw ? null : raw);
                    const off = inner?.gpuOffset ?? 0;
                    const sz = inner?.size ?? raw?.size ?? (nativeBuf ? (nativeBuf as GPUBuffer).size : 0);
                    snapshotRefs.push(nativeBuf, off, sz);
                }
            } else if (slot.kind === 1) {
                const sampler = descriptorSet?.getSampler(slot.gfxBinding);
                const options = slot.samplerOptions!;
                resource = (sampler && this.unwrapSampler(sampler, options)) ?? this.getDefaultSampler(options);
                uid = this.uidOf(resource);
                if (snapshotRefs) {
                    const sRaw = sampler as unknown as {
                        samplerInfo?: Readonly<SamplerInfo>;
                        info?: Readonly<SamplerInfo>;
                    } | null | undefined;
                    const info = sRaw?.samplerInfo ?? sRaw?.info;
                    snapshotRefs.push(
                        sampler, info?.minFilter, info?.magFilter, info?.mipFilter,
                        info?.addressU, info?.addressV, info?.addressW, info?.maxAnisotropy, info?.cmpFunc,
                    );
                }
            } else {
                const tex = descriptorSet?.getTexture(binding);
                const dimension = slot.viewDimension!;
                const role = slot.viewRole!;
                resource = (tex && this.unwrapTextureView(tex, { role, dimension })) ?? this.getDefaultTextureView({
                    dimension, sampleType: slot.sampleType, multisampled: slot.multisampled, storageFormat: slot.storageFormat,
                });
                uid = this.uidOf(resource);
                if (snapshotRefs) {
                    const rawTex = tex as unknown as NativeGfxTextureShape | null | undefined;
                    const nativeTex = rawTex ? this.unwrapTexture(rawTex) : null;
                    const vi = rawTex && (rawTex.isTextureView === true || !rawTex.info) ? rawTex.viewInfo : undefined;
                    snapshotRefs.push(
                        tex, nativeTex, vi?.format, vi?.baseLevel, vi?.levelCount,
                        vi?.baseLayer, vi?.layerCount, vi?.type ?? vi?.textureType,
                    );
                }
            }
            entries.push({ binding, resource });
            uids.push(uid);
            key += `|${uid}`;
        }
        let cacheEntry = this._bindGroups.get(key);
        if (cacheEntry) {
            cacheEntry.lastSerial = this._serial;
        } else {
            const group = this.device.createBindGroup({ layout, entries });
            cacheEntry = { group, uids: uids.slice(), lastSerial: this._serial };
            this._bindGroups.set(key, cacheEntry);
        }
        if (descriptorSet && snapshotRefs) {
            const nextRec: FastBindGroupRecord = {
                bgl: layout,
                group: cacheEntry.group,
                cacheEntry,
                evictEpoch: this._evictEpoch,
                dsVersion: dsVer ?? -1,
                resEpoch,
                refs: snapshotRefs,
            };
            const head = this._dsFastBindGroups.get(descriptorSet);
            if (!head || head.bgl === layout) {
                if (head?.extra) nextRec.extra = head.extra;
                this._dsFastBindGroups.set(descriptorSet, nextRec);
            } else {
                head.extra ??= new Map();
                head.extra.set(layout, nextRec);
            }
        }
        entries.length = 0;
        uids.length = 0;
        return cacheEntry.group;
    }

    public onResourceEvict (uid: number): void {
        let evicted = false;
        for (const [key, entry] of this._bindGroups) {
            if (entry.uids.includes(uid)) {
                this._bindGroups.delete(key);
                evicted = true;
            }
        }
        if (evicted) ++this._evictEpoch;
    }

    private _getOrCreateBGLFromSetData (
        setData: DescriptorSetData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
    ): GPUBindGroupLayout {
        let key = String(this.uidOf(setData));
        if (storageFormatOverrides && storageFormatOverrides.size > 0) {
            const parts: string[] = [key];
            const sorted = Array.from(storageFormatOverrides.entries()).sort((a, b) => a[0] - b[0]);
            for (const [b, fmt] of sorted) parts.push(`${b}=${fmt}`);
            key = parts.join('|');
        }
        let bgl = this._bglCache.get(key);
        if (!bgl) {
            const entries = this._buildBGLEntries(setData.descriptorSetLayoutData, storageFormatOverrides);
            bgl = entries.length === 0
                ? this.getEmptyBindGroupLayout()
                : this.device.createBindGroupLayout({ entries });
            this._bglCache.set(key, bgl);
            this._layoutEntries.set(bgl, entries);
            const compiled: CompiledSlotMeta[] = new Array(entries.length);
            let dynCount = 0;
            for (let i = 0; i < entries.length; ++i) {
                const slot = entries[i];
                if (slot.buffer) {
                    if (slot.buffer.hasDynamicOffset) ++dynCount;
                    compiled[i] = {
                        kind: 0,
                        binding: slot.binding,
                        gfxBinding: slot.binding,
                        isUniform: slot.buffer.type === 'uniform',
                    };
                } else if (slot.sampler) {
                    const comparison = slot.sampler.type === 'comparison';
                    const nonFiltering = slot.sampler.type === 'non-filtering';
                    compiled[i] = {
                        kind: 1,
                        binding: slot.binding,
                        gfxBinding: this._samplerGfxBindings.get(slot) ?? slot.binding,
                        isUniform: false,
                        samplerOptions: comparison
                            ? (nonFiltering ? SAMPLER_OPT_COMPARISON_NON_FILTERING : SAMPLER_OPT_COMPARISON)
                            : (nonFiltering ? SAMPLER_OPT_NON_FILTERING : SAMPLER_OPT_DEFAULT),
                    };
                } else {
                    compiled[i] = {
                        kind: 2,
                        binding: slot.binding,
                        gfxBinding: slot.binding,
                        isUniform: false,
                        viewRole: slot.storageTexture ? 'storage' : 'sampled',
                        viewDimension: (slot.storageTexture ?? slot.texture)!.viewDimension!,
                        sampleType: slot.texture?.sampleType,
                        multisampled: slot.texture?.multisampled,
                        storageFormat: slot.storageTexture?.format,
                    };
                }
            }
            this._compiledSlots.set(bgl, compiled);
            this._layoutDynamicCounts.set(bgl, dynCount);
        }
        return bgl;
    }

    private _buildBGLEntries (
        layoutData: DescriptorSetLayoutData,
        storageFormatOverrides?: ReadonlyMap<number, GPUTextureFormat>,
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
                    entries.push({
                        binding,
                        visibility,
                        sampler: { type: this._resolveSamplerBindingType(block.sampleType) },
                    });
                    break;
                case DescriptorTypeOrder.TEXTURE:
                case DescriptorTypeOrder.INPUT_ATTACHMENT:
                case DescriptorTypeOrder.SAMPLER_TEXTURE: {
                    const multisampled = block.viewDimension === ViewDimension.TEX2DMS || block.viewDimension === ViewDimension.TEX2DMS_ARRAY;
                    const sampleType = gfxSampleTypeToGPU(block.sampleType, multisampled);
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
                            sampler: { type: sampleType === 'unfilterable-float' ? 'non-filtering' : this._resolveSamplerBindingType(block.sampleType) },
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

    private _resolveSamplerBindingType (sampleType: SampleType): GPUSamplerBindingType {
        const gpuType = gfxSampleTypeToGPU(sampleType, false);
        if (gpuType === 'depth') {
            return 'comparison';
        }
        if (gpuType === 'unfilterable-float' || gpuType === 'sint' || gpuType === 'uint') {
            return 'non-filtering';
        }
        return 'filtering';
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
        const name = this._layoutGraph.valueNames[descriptorID];
        if (name && this._resourceGraph.contains(name)) {
            const vid = this._resourceGraph.vertex(name);
            const desc = this._resourceGraph.getDesc(vid);
            const mapped = gfxFormatToGPUTextureFormat(desc.format);
            if (mapped) return mapped;
        }
        return 'rgba8unorm';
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
        return { buffer: buf, offset: 0, size: buf.size ?? 0 };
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

    public unwrapBufferSliceInto (
        buf: object | null | undefined,
        out: { buffer: GPUBuffer | null; offset: number; size: number },
    ): boolean {
        if (!buf) {
            out.buffer = null;
            return false;
        }
        const raw = buf as NativeGfxBufferShape;
        const inner = raw.gpuBuffer;
        if (inner?.gpuBuffer) {
            out.buffer = inner.gpuBuffer;
            out.offset = inner.gpuOffset ?? 0;
            out.size = inner.size ?? raw.size ?? inner.gpuBuffer.size ?? 0;
            return true;
        }
        if (!('gpuBuffer' in raw) && isGPUBufferLike(buf)) {
            out.buffer = buf;
            out.offset = 0;
            out.size = buf.size;
            return true;
        }
        out.buffer = null;
        return false;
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
        this._compiledSlots.clear();
        this._layoutDynamicCounts.clear();
        this._bindGroups.clear();
        this._dsFastBindGroups = new WeakMap();
        ++this._evictEpoch;
        this._programLayoutCache.clear();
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
