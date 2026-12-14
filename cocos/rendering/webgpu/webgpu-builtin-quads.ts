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

import type { Rect } from '../../gfx';
import type { WebGPUBufferSlice } from './webgpu-pass-binding-table';
import type { WebGPURenderTargetSignature, WebGPUVertexStreamLayout } from './webgpu-pipeline-cache';
import type { WebGPURenderPassBuildResult } from './webgpu-resource-table';
import type { WebGPUExtractedDrawBindings } from './webgpu-scene-bridge';

type RenderArea = Readonly<Pick<Rect, 'x' | 'y' | 'width' | 'height'>>;
type ClearComponent = 'f32' | 'i32' | 'u32';

export interface WebGPUPartialClear {
    readonly pipeline: GPURenderPipeline;
    readonly bindGroup: GPUBindGroup;
    readonly area: RenderArea;
    readonly width: number;
    readonly height: number;
    readonly stencilRef: number | null;
}

const VERTICES = new Float32Array([
    -1, -1, 0, 1,
    1, -1, 1, 1,
    -1, 1, 0, 0,
    1, 1, 1, 0,
]);
const INDICES = new Uint16Array([0, 1, 2, 1, 3, 2]);
const VERTEX_STRIDE = 4 * Float32Array.BYTES_PER_ELEMENT;
const CLEAR_STENCIL: GPUStencilFaceState = { passOp: 'replace' };
const GPU_BUF_COPY_DST = 0x0008;
const GPU_BUF_INDEX = 0x0010;
const GPU_BUF_VERTEX = 0x0020;
const GPU_BUF_UNIFORM = 0x0040;
const GPU_STAGE_VERTEX_FRAGMENT = 0x1 | 0x2;
const GPU_COLOR_WRITE_ALL = 0xF;

function clearComponent (format: GPUTextureFormat): ClearComponent {
    return format.endsWith('sint') ? 'i32' : format.endsWith('uint') ? 'u32' : 'f32';
}

export class WebGPUBuiltinQuads {
    public readonly fullscreenVertexLayouts: readonly WebGPUVertexStreamLayout[] = [{
        arrayStride: VERTEX_STRIDE,
        stepMode: 'vertex',
        attributes: [
            { name: 'a_position', offset: 0, format: 'float32x2' },
            { name: 'a_texCoord', offset: 8, format: 'float32x2' },
        ],
    }];
    public readonly fullscreenBindings: WebGPUExtractedDrawBindings;

    private readonly _vertexBuffer: WebGPUBufferSlice;
    private readonly _indexBuffer: WebGPUBufferSlice;
    private readonly _clearPipelines = new Map<string, GPURenderPipeline>();
    private readonly _clearUniforms: { buffer: GPUBuffer; bindGroup: GPUBindGroup }[] = [];
    private readonly _clearBindGroupLayout: GPUBindGroupLayout;
    private readonly _clearPipelineLayout: GPUPipelineLayout;
    private _clearCursor = 0;

    constructor (private readonly _device: GPUDevice) {
        this._vertexBuffer = this._createBuffer(VERTICES, GPU_BUF_VERTEX);
        this._indexBuffer = this._createBuffer(INDICES, GPU_BUF_INDEX);
        this.fullscreenBindings = {
            vertexBuffers: [this._vertexBuffer],
            indexBuffer: this._indexBuffer,
            indexFormat: 'uint16',
            indirectBuffer: null,
            drawInfo: { vertexCount: 4, firstVertex: 0, indexCount: INDICES.length, firstIndex: 0, vertexOffset: 0, instanceCount: 1, firstInstance: 0 },
        };
        this._clearBindGroupLayout = _device.createBindGroupLayout({
            entries: [{ binding: 0, visibility: GPU_STAGE_VERTEX_FRAGMENT, buffer: { type: 'uniform' } }],
        });
        this._clearPipelineLayout = _device.createPipelineLayout({ bindGroupLayouts: [this._clearBindGroupLayout] });
    }

    // 上一帧提交后才能复用清屏 uniform，每次清屏使用独立的 buffer。
    public beginFrame (): void {
        this._clearCursor = 0;
    }

    public drawBlit (pass: GPURenderPassEncoder): void {
        pass.drawIndexed(INDICES.length);
    }

    // 在 beginRenderPass 前保留附件现有内容，由清屏 Quad 写入指定区域。
    public preparePartialClear (target: WebGPURenderPassBuildResult, area: RenderArea): WebGPUPartialClear | null {
        const { width, height, descriptor, targetSignature } = target;
        if (area.x === 0 && area.y === 0 && area.width === width && area.height === height) return null;

        const attachment = descriptor.depthStencilAttachment;
        const depth = attachment?.depthLoadOp === 'clear';
        const stencil = attachment?.stencilLoadOp === 'clear';
        const colorAttachments = Array.from(descriptor.colorAttachments);
        const colors = colorAttachments.map((color) => color?.loadOp === 'clear');
        if (!(depth || stencil || colors.includes(true))) return null;

        const { colorFormats } = targetSignature;
        const values = new ArrayBuffer(16 * (1 + colorFormats.length));
        const floats = new Float32Array(values);
        for (let i = 0; i < colorAttachments.length; ++i) {
            const colorAttachment = colorAttachments[i];
            if (colorAttachment?.loadOp !== 'clear') continue;
            colorAttachment.loadOp = 'load';
            const color = colorAttachment.clearValue;
            if (color) {
                const type = clearComponent(colorFormats[i]);
                const data = type === 'f32' ? floats : type === 'i32' ? new Int32Array(values) : new Uint32Array(values);
                data.set(Symbol.iterator in color ? Array.from(color) : [color.r, color.g, color.b, color.a], 4 * (1 + i));
            }
        }
        if (depth) {
            attachment.depthLoadOp = 'load';
            floats[0] = attachment.depthClearValue!;
        }
        if (stencil) attachment.stencilLoadOp = 'load';
        if (Math.trunc(area.width) === 0 || Math.trunc(area.height) === 0) return null;

        const pipeline = this._getClearPipeline(targetSignature, colors, depth, stencil);
        const index = this._clearCursor++;
        let uniform = this._clearUniforms[index];
        if (!uniform || uniform.buffer.size < values.byteLength) {
            uniform?.buffer.destroy();
            const buffer = this._device.createBuffer({ size: values.byteLength, usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST });
            const bindGroup = this._device.createBindGroup({ layout: this._clearBindGroupLayout, entries: [{ binding: 0, resource: { buffer } }] });
            uniform = this._clearUniforms[index] = { buffer, bindGroup };
        }
        this._device.queue.writeBuffer(uniform.buffer, 0, values);
        return { pipeline, bindGroup: uniform.bindGroup, area: { ...area }, width, height, stencilRef: stencil ? (attachment.stencilClearValue ?? 0) & 0xFF : null };
    }

    // 在 RenderPass 内部按命令顺序清除指定 MRT 目标和/或深度模板（支持全视口与局部视口）。
    public prepareTargetClear (
        target: WebGPURenderPassBuildResult,
        area: RenderArea,
        colors: readonly boolean[],
        colorValues: readonly (readonly [number, number, number, number] | null | undefined)[],
        depth = false,
        depthValue = 1,
        stencil = false,
        stencilValue = 0,
    ): WebGPUPartialClear | null {
        const { width, height, targetSignature } = target;
        if (!(depth || stencil || colors.includes(true))) return null;
        if (Math.trunc(area.width) <= 0 || Math.trunc(area.height) <= 0) return null;

        const { colorFormats } = targetSignature;
        const values = new ArrayBuffer(16 * (1 + colorFormats.length));
        const floats = new Float32Array(values);
        for (let i = 0; i < colorFormats.length; ++i) {
            if (!colors[i]) continue;
            const color = colorValues[i];
            if (color) {
                const type = clearComponent(colorFormats[i]);
                const data = type === 'f32' ? floats : type === 'i32' ? new Int32Array(values) : new Uint32Array(values);
                data.set(color, 4 * (1 + i));
            }
        }
        if (depth) floats[0] = depthValue;

        const pipeline = this._getClearPipeline(targetSignature, colors, depth, stencil);
        const index = this._clearCursor++;
        let uniform = this._clearUniforms[index];
        if (!uniform || uniform.buffer.size < values.byteLength) {
            uniform?.buffer.destroy();
            const buffer = this._device.createBuffer({ size: values.byteLength, usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST });
            const bindGroup = this._device.createBindGroup({ layout: this._clearBindGroupLayout, entries: [{ binding: 0, resource: { buffer } }] });
            uniform = this._clearUniforms[index] = { buffer, bindGroup };
        }
        this._device.queue.writeBuffer(uniform.buffer, 0, values);
        return { pipeline, bindGroup: uniform.bindGroup, area: { ...area }, width, height, stencilRef: stencil ? stencilValue & 0xFF : null };
    }

    public drawPartialClear (pass: GPURenderPassEncoder, clear: WebGPUPartialClear): void {
        const { x, y, width, height } = clear.area;
        pass.setViewport(0, 0, clear.width, clear.height, 0, 1);
        pass.setScissorRect(x, y, width, height);
        pass.setPipeline(clear.pipeline);
        pass.setBindGroup(0, clear.bindGroup);
        pass.setVertexBuffer(0, this._vertexBuffer.buffer);
        pass.setIndexBuffer(this._indexBuffer.buffer, 'uint16');
        if (clear.stencilRef !== null) pass.setStencilReference(clear.stencilRef);
        pass.drawIndexed(INDICES.length);
    }

    public destroy (): void {
        this._vertexBuffer.buffer.destroy();
        this._indexBuffer.buffer.destroy();
        for (const { buffer } of this._clearUniforms) buffer.destroy();
        this._clearUniforms.length = 0;
        this._clearPipelines.clear();
    }

    private _getClearPipeline (
        signature: WebGPURenderTargetSignature, colors: readonly boolean[], depth: boolean, stencil: boolean,
    ): GPURenderPipeline {
        const { colorFormats, depthStencilFormat, sampleCount, depthReadOnly, stencilReadOnly } = signature;
        const key = `${colorFormats.join(',')}|${depthStencilFormat}|${sampleCount}|${+!!depthReadOnly}${+!!stencilReadOnly}`
            + `|${colors.map(Number).join('')}${+depth}${+stencil}`;
        const cached = this._clearPipelines.get(key);
        if (cached) return cached;

        const outputs: string[] = [];
        const writes: string[] = [];
        const targets = colorFormats.map((format, i): GPUColorTargetState => {
            if (colors[i]) {
                const type = `vec4<${clearComponent(format)}>`;
                outputs.push(`@location(${i}) color${i}: ${type},`);
                writes.push(`output.color${i} = bitcast<${type}>(clearValues[${i + 1}]);`);
            }
            return { format, writeMask: colors[i] ? GPU_COLOR_WRITE_ALL : 0 };
        });
        const fragment = outputs.length ? `
            struct ClearOutput { ${outputs.join('\n')} }
            @fragment fn clearFragment() -> ClearOutput {
                var output: ClearOutput;
                ${writes.join('\n')}
                return output;
            }` : '@fragment fn clearFragment() {}';
        const module = this._device.createShaderModule({ code: `
            @group(0) @binding(0) var<uniform> clearValues: array<vec4u, ${colorFormats.length + 1}>;
            @vertex fn clearVertex(@location(0) position: vec2f) -> @builtin(position) vec4f {
                return vec4f(position, bitcast<f32>(clearValues[0].x), 1.0);
            }
            ${fragment}
        ` });
        const pipeline = this._device.createRenderPipeline({
            layout: this._clearPipelineLayout,
            vertex: { module, entryPoint: 'clearVertex', buffers: [{
                arrayStride: VERTEX_STRIDE,
                attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
            }] },
            fragment: targets.length ? { module, entryPoint: 'clearFragment', targets } : undefined,
            depthStencil: depthStencilFormat ? {
                format: depthStencilFormat,
                depthWriteEnabled: depthStencilFormat === 'stencil8' ? undefined : depth,
                depthCompare: depthStencilFormat === 'stencil8' ? undefined : 'always',
                stencilFront: stencil ? CLEAR_STENCIL : undefined,
                stencilBack: stencil ? CLEAR_STENCIL : undefined,
                stencilWriteMask: stencil ? 0xFF : 0,
            } : undefined,
            multisample: { count: sampleCount },
        });
        this._clearPipelines.set(key, pipeline);
        return pipeline;
    }

    private _createBuffer (data: Float32Array | Uint16Array, usage: GPUBufferUsageFlags): WebGPUBufferSlice {
        const size = data.byteLength;
        const buffer = this._device.createBuffer({ size, usage: usage | GPU_BUF_COPY_DST });
        this._device.queue.writeBuffer(buffer, 0, data);
        return { buffer, offset: 0, size };
    }
}
