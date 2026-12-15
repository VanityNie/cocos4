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

export interface WebGPUCapabilities {
    readonly float32Filterable: boolean;
    readonly float32Blendable: boolean;
    readonly depth32FloatStencil8: boolean;
    readonly minUniformBufferOffsetAlignment: number;
    readonly minStorageBufferOffsetAlignment: number;
    readonly maxUniformBufferBindingSize: number;
    readonly maxStorageBufferBindingSize: number;
    readonly maxDynamicUniformBuffersPerPipelineLayout: number;
    readonly maxDynamicStorageBuffersPerPipelineLayout: number;
    readonly maxColorAttachments: number;
    readonly maxBufferSize: number;
    readonly maxBindGroups: number;
}

export function createWebGPUCapabilities (device: GPUDevice): WebGPUCapabilities {
    const { features, limits } = device;
    return {
        float32Filterable: features?.has?.('float32-filterable') ?? false,
        float32Blendable: features?.has?.('float32-blendable') ?? false,
        depth32FloatStencil8: features?.has?.('depth32float-stencil8') ?? false,
        minUniformBufferOffsetAlignment: limits?.minUniformBufferOffsetAlignment ?? 256,
        minStorageBufferOffsetAlignment: limits?.minStorageBufferOffsetAlignment ?? 256,
        maxUniformBufferBindingSize: limits?.maxUniformBufferBindingSize ?? 65536,
        maxStorageBufferBindingSize: limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
        maxDynamicUniformBuffersPerPipelineLayout: limits?.maxDynamicUniformBuffersPerPipelineLayout ?? 8,
        maxDynamicStorageBuffersPerPipelineLayout: limits?.maxDynamicStorageBuffersPerPipelineLayout ?? 4,
        maxColorAttachments: limits?.maxColorAttachments ?? 8,
        maxBufferSize: limits?.maxBufferSize ?? 256 * 1024 * 1024,
        maxBindGroups: limits?.maxBindGroups ?? 4,
    };
}
