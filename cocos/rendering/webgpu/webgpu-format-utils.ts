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

import {
    Address,
    BlendFactor,
    BlendOp,
    ComparisonFunc,
    CullMode,
    Filter,
    Format,
    MemoryAccessBit,
    PrimitiveMode,
    SampleType,
    ShaderStageFlagBit,
    StencilOp,
    TextureType,
    ViewDimension,
} from '../../gfx';
import type { ShaderStageFlags } from '../../gfx';

/**
 * Pure conversion from Cocos gfx.Format to native WebGPU GPUTextureFormat.
 * Returns null if the format has no direct WebGPU texture format mapping.
 */
export function gfxFormatToGPUTextureFormat (format: Format): GPUTextureFormat | null {
    switch (format) {
    case Format.R8: return 'r8unorm';
    case Format.R8SN: return 'r8snorm';
    case Format.R8UI: return 'r8uint';
    case Format.R8I: return 'r8sint';
    case Format.RG8: return 'rg8unorm';
    case Format.RG8SN: return 'rg8snorm';
    case Format.RG8UI: return 'rg8uint';
    case Format.RG8I: return 'rg8sint';
    case Format.BGRA8: return 'bgra8unorm';
    case Format.RGBA8: return 'rgba8unorm';
    case Format.SRGB8_A8: return 'rgba8unorm-srgb';
    case Format.RGBA8SN: return 'rgba8snorm';
    case Format.RGBA8UI: return 'rgba8uint';
    case Format.RGBA8I: return 'rgba8sint';
    case Format.R16I: return 'r16sint';
    case Format.R16UI: return 'r16uint';
    case Format.R16F: return 'r16float';
    case Format.RG16I: return 'rg16sint';
    case Format.RG16UI: return 'rg16uint';
    case Format.RG16F: return 'rg16float';
    case Format.RGBA16I: return 'rgba16sint';
    case Format.RGBA16UI: return 'rgba16uint';
    case Format.RGBA16F: return 'rgba16float';
    case Format.R32I: return 'r32sint';
    case Format.R32UI: return 'r32uint';
    case Format.R32F: return 'r32float';
    case Format.RG32I: return 'rg32sint';
    case Format.RG32UI: return 'rg32uint';
    case Format.RG32F: return 'rg32float';
    case Format.RGBA32I: return 'rgba32sint';
    case Format.RGBA32UI: return 'rgba32uint';
    case Format.RGBA32F: return 'rgba32float';
    case Format.RGB10A2: return 'rgb10a2unorm';
    case Format.RGB10A2UI: return 'rgb10a2uint';
    case Format.R11G11B10F: return 'rg11b10ufloat';
    case Format.RGB9E5: return 'rgb9e5ufloat';

    case Format.DEPTH: return 'depth24plus';
    case Format.DEPTH_STENCIL: return 'depth24plus-stencil8';

    case Format.BC1_ALPHA: return 'bc1-rgba-unorm';
    case Format.BC1_SRGB_ALPHA: return 'bc1-rgba-unorm-srgb';
    case Format.BC2: return 'bc2-rgba-unorm';
    case Format.BC2_SRGB: return 'bc2-rgba-unorm-srgb';
    case Format.BC3: return 'bc3-rgba-unorm';
    case Format.BC3_SRGB: return 'bc3-rgba-unorm-srgb';
    case Format.BC4: return 'bc4-r-unorm';
    case Format.BC4_SNORM: return 'bc4-r-snorm';
    case Format.BC5: return 'bc5-rg-unorm';
    case Format.BC5_SNORM: return 'bc5-rg-snorm';
    case Format.BC6H_SF16: return 'bc6h-rgb-float';
    case Format.BC6H_UF16: return 'bc6h-rgb-ufloat';
    case Format.BC7: return 'bc7-rgba-unorm';
    case Format.BC7_SRGB: return 'bc7-rgba-unorm-srgb';

    case Format.ETC2_RGB8: return 'etc2-rgb8unorm';
    case Format.ETC2_SRGB8: return 'etc2-rgb8unorm-srgb';
    case Format.ETC2_RGB8_A1: return 'etc2-rgb8a1unorm';
    case Format.ETC2_SRGB8_A1: return 'etc2-rgb8a1unorm-srgb';
    case Format.ETC2_RGBA8: return 'etc2-rgba8unorm';
    case Format.ETC2_SRGB8_A8: return 'etc2-rgba8unorm-srgb';
    case Format.EAC_R11: return 'eac-r11unorm';
    case Format.EAC_R11SN: return 'eac-r11snorm';
    case Format.EAC_RG11: return 'eac-rg11unorm';
    case Format.EAC_RG11SN: return 'eac-rg11snorm';

    case Format.ASTC_RGBA_4X4: return 'astc-4x4-unorm';
    case Format.ASTC_SRGBA_4X4: return 'astc-4x4-unorm-srgb';
    case Format.ASTC_RGBA_5X4: return 'astc-5x4-unorm';
    case Format.ASTC_SRGBA_5X4: return 'astc-5x4-unorm-srgb';
    case Format.ASTC_RGBA_5X5: return 'astc-5x5-unorm';
    case Format.ASTC_SRGBA_5X5: return 'astc-5x5-unorm-srgb';
    case Format.ASTC_RGBA_6X5: return 'astc-6x5-unorm';
    case Format.ASTC_SRGBA_6X5: return 'astc-6x5-unorm-srgb';
    case Format.ASTC_RGBA_6X6: return 'astc-6x6-unorm';
    case Format.ASTC_SRGBA_6X6: return 'astc-6x6-unorm-srgb';
    case Format.ASTC_RGBA_8X5: return 'astc-8x5-unorm';
    case Format.ASTC_SRGBA_8X5: return 'astc-8x5-unorm-srgb';
    case Format.ASTC_RGBA_8X6: return 'astc-8x6-unorm';
    case Format.ASTC_SRGBA_8X6: return 'astc-8x6-unorm-srgb';
    case Format.ASTC_RGBA_8X8: return 'astc-8x8-unorm';
    case Format.ASTC_SRGBA_8X8: return 'astc-8x8-unorm-srgb';
    case Format.ASTC_RGBA_10X5: return 'astc-10x5-unorm';
    case Format.ASTC_SRGBA_10X5: return 'astc-10x5-unorm-srgb';
    case Format.ASTC_RGBA_10X6: return 'astc-10x6-unorm';
    case Format.ASTC_SRGBA_10X6: return 'astc-10x6-unorm-srgb';
    case Format.ASTC_RGBA_10X8: return 'astc-10x8-unorm';
    case Format.ASTC_SRGBA_10X8: return 'astc-10x8-unorm-srgb';
    case Format.ASTC_RGBA_10X10: return 'astc-10x10-unorm';
    case Format.ASTC_SRGBA_10X10: return 'astc-10x10-unorm-srgb';
    case Format.ASTC_RGBA_12X10: return 'astc-12x10-unorm';
    case Format.ASTC_SRGBA_12X10: return 'astc-12x10-unorm-srgb';
    case Format.ASTC_RGBA_12X12: return 'astc-12x12-unorm';
    case Format.ASTC_SRGBA_12X12: return 'astc-12x12-unorm-srgb';

    default:
        return null;
    }
}

/**
 * Pure conversion from Cocos gfx.Format to native WebGPU GPUVertexFormat.
 * Returns null if the format is not a valid WebGPU vertex format.
 */
export function gfxFormatToGPUVertexFormat (format: Format): GPUVertexFormat | null {
    switch (format) {
    case Format.R32F: return 'float32';
    case Format.R32UI: return 'uint32';
    case Format.R32I: return 'sint32';
    case Format.RG8: return 'unorm8x2';
    case Format.RG8SN: return 'snorm8x2';
    case Format.RG8UI: return 'uint8x2';
    case Format.RG8I: return 'sint8x2';
    case Format.RG16F: return 'float16x2';
    case Format.RG16UI: return 'uint16x2';
    case Format.RG16I: return 'sint16x2';
    case Format.RG32F: return 'float32x2';
    case Format.RG32UI: return 'uint32x2';
    case Format.RG32I: return 'sint32x2';
    case Format.RGB32F: return 'float32x3';
    case Format.RGB32UI: return 'uint32x3';
    case Format.RGB32I: return 'sint32x3';
    case Format.BGRA8: return 'unorm8x4-bgra';
    case Format.RGBA8: return 'unorm8x4';
    case Format.SRGB8_A8:
    case Format.RGBA8UI: return 'uint8x4';
    case Format.RGBA8SN: return 'snorm8x4';
    case Format.RGBA8I: return 'sint8x4';
    case Format.RGBA16F: return 'float16x4';
    case Format.RGBA16UI: return 'uint16x4';
    case Format.RGBA16I: return 'sint16x4';
    case Format.RGBA32F: return 'float32x4';
    case Format.RGBA32UI: return 'uint32x4';
    case Format.RGBA32I: return 'sint32x4';
    default:
        return null;
    }
}

export function isUnfilterableFloatFormat (format: GPUTextureFormat, float32Filterable = false): boolean {
    if (float32Filterable) return false;
    return format === 'r32float' || format === 'rg32float' || format === 'rgba32float';
}

export function isDepthStencilFormat (format: GPUTextureFormat): boolean {
    return format === 'depth16unorm'
        || format === 'depth24plus'
        || format === 'depth24plus-stencil8'
        || format === 'depth32float'
        || format === 'depth32float-stencil8'
        || format === 'stencil8';
}

export function hasStencilFormat (format: GPUTextureFormat): boolean {
    return format === 'depth24plus-stencil8'
        || format === 'depth32float-stencil8'
        || format === 'stencil8';
}

export function gfxPrimitiveToGPUTopology (mode: PrimitiveMode): GPUPrimitiveTopology {
    switch (mode) {
    case PrimitiveMode.POINT_LIST: return 'point-list';
    case PrimitiveMode.LINE_LIST:
    case PrimitiveMode.LINE_LIST_ADJACENCY:
    case PrimitiveMode.ISO_LINE_LIST: return 'line-list';
    case PrimitiveMode.LINE_STRIP:
    case PrimitiveMode.LINE_LOOP:
    case PrimitiveMode.LINE_STRIP_ADJACENCY: return 'line-strip';
    case PrimitiveMode.TRIANGLE_STRIP:
    case PrimitiveMode.TRIANGLE_FAN:
    case PrimitiveMode.TRIANGLE_STRIP_ADJACENCY:
    case PrimitiveMode.TRIANGLE_PATCH_ADJACENCY:
    case PrimitiveMode.QUAD_PATCH_LIST: return 'triangle-strip';
    case PrimitiveMode.TRIANGLE_LIST:
    case PrimitiveMode.TRIANGLE_LIST_ADJACENCY:
    default:
        return 'triangle-list';
    }
}

export function gfxCompareToGPUCompare (func: ComparisonFunc): GPUCompareFunction {
    switch (func) {
    case ComparisonFunc.NEVER: return 'never';
    case ComparisonFunc.LESS: return 'less';
    case ComparisonFunc.EQUAL: return 'equal';
    case ComparisonFunc.LESS_EQUAL: return 'less-equal';
    case ComparisonFunc.GREATER: return 'greater';
    case ComparisonFunc.NOT_EQUAL: return 'not-equal';
    case ComparisonFunc.GREATER_EQUAL: return 'greater-equal';
    case ComparisonFunc.ALWAYS:
    default:
        return 'always';
    }
}

export function gfxBlendFactorToGPU (factor: BlendFactor): GPUBlendFactor {
    switch (factor) {
    case BlendFactor.ZERO: return 'zero';
    case BlendFactor.ONE: return 'one';
    case BlendFactor.SRC_ALPHA: return 'src-alpha';
    case BlendFactor.DST_ALPHA: return 'dst-alpha';
    case BlendFactor.ONE_MINUS_SRC_ALPHA: return 'one-minus-src-alpha';
    case BlendFactor.ONE_MINUS_DST_ALPHA: return 'one-minus-dst-alpha';
    case BlendFactor.SRC_COLOR: return 'src';
    case BlendFactor.DST_COLOR: return 'dst';
    case BlendFactor.ONE_MINUS_SRC_COLOR: return 'one-minus-src';
    case BlendFactor.ONE_MINUS_DST_COLOR: return 'one-minus-dst';
    case BlendFactor.SRC_ALPHA_SATURATE: return 'src-alpha-saturated';
    case BlendFactor.CONSTANT_COLOR:
    case BlendFactor.CONSTANT_ALPHA: return 'constant';
    case BlendFactor.ONE_MINUS_CONSTANT_COLOR:
    case BlendFactor.ONE_MINUS_CONSTANT_ALPHA: return 'one-minus-constant';
    default:
        return 'one';
    }
}

export function usesConstantBlendFactor (factor: BlendFactor): boolean {
    return factor === BlendFactor.CONSTANT_COLOR
        || factor === BlendFactor.CONSTANT_ALPHA
        || factor === BlendFactor.ONE_MINUS_CONSTANT_COLOR
        || factor === BlendFactor.ONE_MINUS_CONSTANT_ALPHA;
}

export function gfxBlendOpToGPU (op: BlendOp): GPUBlendOperation {
    switch (op) {
    case BlendOp.SUB: return 'subtract';
    case BlendOp.REV_SUB: return 'reverse-subtract';
    case BlendOp.MIN: return 'min';
    case BlendOp.MAX: return 'max';
    case BlendOp.ADD:
    default:
        return 'add';
    }
}

export function gfxStencilOpToGPU (op: StencilOp): GPUStencilOperation {
    switch (op) {
    case StencilOp.ZERO: return 'zero';
    case StencilOp.KEEP: return 'keep';
    case StencilOp.REPLACE: return 'replace';
    case StencilOp.INCR: return 'increment-clamp';
    case StencilOp.DECR: return 'decrement-clamp';
    case StencilOp.INVERT: return 'invert';
    case StencilOp.INCR_WRAP: return 'increment-wrap';
    case StencilOp.DECR_WRAP: return 'decrement-wrap';
    default:
        return 'keep';
    }
}

export function gfxCullModeToGPU (mode: CullMode): GPUCullMode {
    switch (mode) {
    case CullMode.FRONT: return 'front';
    case CullMode.BACK: return 'back';
    case CullMode.NONE:
    default:
        return 'none';
    }
}

export function gfxFilterToGPU (filter: Filter): GPUFilterMode {
    switch (filter) {
    case Filter.LINEAR:
    case Filter.ANISOTROPIC:
        return 'linear';
    case Filter.POINT:
    case Filter.NONE:
    default:
        return 'nearest';
    }
}

export function gfxAddressToGPU (addr: Address): GPUAddressMode {
    switch (addr) {
    case Address.WRAP: return 'repeat';
    case Address.MIRROR: return 'mirror-repeat';
    case Address.CLAMP:
    case Address.BORDER:
    default:
        return 'clamp-to-edge';
    }
}

const GPU_STAGE_VERTEX = 0x1;
const GPU_STAGE_FRAGMENT = 0x2;
const GPU_STAGE_COMPUTE = 0x4;

export function gfxStageToGPUShaderStage (stage: ShaderStageFlags): GPUShaderStageFlags {
    let flags = 0;
    if (stage & ShaderStageFlagBit.VERTEX) flags |= GPU_STAGE_VERTEX;
    if (stage & ShaderStageFlagBit.FRAGMENT) flags |= GPU_STAGE_FRAGMENT;
    if (stage & ShaderStageFlagBit.COMPUTE) flags |= GPU_STAGE_COMPUTE;
    if (stage === ShaderStageFlagBit.ALL || flags === 0) {
        flags = GPU_STAGE_VERTEX | GPU_STAGE_FRAGMENT | GPU_STAGE_COMPUTE;
    }
    return flags;
}

export function gfxViewDimensionToGPU (dim: ViewDimension): GPUTextureViewDimension {
    switch (dim) {
    case ViewDimension.TEX1D: return '1d';
    case ViewDimension.TEX2D: return '2d';
    case ViewDimension.TEX2D_ARRAY:
    case ViewDimension.TEX2DMS_ARRAY: return '2d-array';
    case ViewDimension.TEXCUBE_ARRAY: return 'cube-array';
    case ViewDimension.TEXCUBE: return 'cube';
    case ViewDimension.TEX3D: return '3d';
    default:
        return '2d';
    }
}

export function gfxTextureTypeToGPUViewDimension (type: TextureType): GPUTextureViewDimension {
    switch (type) {
    case TextureType.TEX1D: return '1d';
    case TextureType.TEX1D_ARRAY:
    case TextureType.TEX2D_ARRAY: return '2d-array';
    case TextureType.CUBE: return 'cube';
    case TextureType.TEX3D: return '3d';
    case TextureType.TEX2D:
    default:
        return '2d';
    }
}

export function gfxSampleTypeToGPU (sampleType: SampleType, multisampled = false): GPUTextureSampleType {
    switch (sampleType) {
    case SampleType.UNFILTERABLE_FLOAT: return 'unfilterable-float';
    case SampleType.SINT: return 'sint';
    case SampleType.UINT: return 'uint';
    case SampleType.FLOAT:
    default:
        return multisampled ? 'unfilterable-float' : 'float';
    }
}

export interface WebGPUTextureSampling {
    readonly format?: GPUTextureFormat;
    readonly comparison?: boolean;
}

// 按 descriptorID 指定格式与比较采样，BindGroup 与 PSO 使用同一份数据。
export type WebGPUTextureSamplingOverrides = ReadonlyMap<number, WebGPUTextureSampling>;

export function textureSamplingOverridesKey (overrides?: WebGPUTextureSamplingOverrides): string {
    return overrides?.size
        ? Array.from(overrides.entries()).sort((a, b) => a[0] - b[0]).map(([id, { format, comparison }]) => `${id}=${format ?? ''}:${comparison === true}`).join('|')
        : '';
}

export function resolveTextureSampling (
    gfxSampleType: SampleType,
    textureFormat: GPUTextureFormat | null | undefined,
    float32Filterable: boolean,
    isComparison = false,
    multisampled = false,
): { sampleType: GPUTextureSampleType; samplerType: GPUSamplerBindingType } {
    if (isComparison) return { sampleType: 'depth', samplerType: 'comparison' };
    if (textureFormat === 'stencil8') return { sampleType: 'uint', samplerType: 'non-filtering' };
    // Cocos 的 sampler2D 经 GLSL 编译后以 texture_2d<f32> 读取深度。
    if (textureFormat === 'depth32float') return { sampleType: 'unfilterable-float', samplerType: 'non-filtering' };
    if (textureFormat && isDepthStencilFormat(textureFormat)) return { sampleType: 'depth', samplerType: 'non-filtering' };
    const sampleType = textureFormat && isUnfilterableFloatFormat(textureFormat, float32Filterable)
        ? 'unfilterable-float' : gfxSampleTypeToGPU(gfxSampleType, multisampled);
    return { sampleType, samplerType: sampleType === 'float' ? 'filtering' : 'non-filtering' };
}

export function gfxMemoryAccessToStorageTextureAccess (access: MemoryAccessBit): GPUStorageTextureAccess {
    if (access === MemoryAccessBit.READ_WRITE) return 'read-write';
    if (access === MemoryAccessBit.READ_ONLY) return 'read-only';
    return 'write-only';
}

export function gfxMemoryAccessToStorageBufferType (access: MemoryAccessBit): GPUBufferBindingType {
    return access === MemoryAccessBit.READ_ONLY ? 'read-only-storage' : 'storage';
}
