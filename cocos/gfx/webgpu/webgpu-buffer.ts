/*
 Copyright (c) 2024 Xiamen Yaji Software Co., Ltd.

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

import { warnID } from '../../core/platform/debug';
import { Buffer } from '../base/buffer';

import {
    BufferUsageBit,
    IndirectBuffer,
    BufferSource,
    BufferInfo,
    BufferViewInfo,
} from '../base/define';
import { WebGPUDeviceManager } from './define';
import {
    WebGPUCmdFuncCreateBuffer,
    WebGPUCmdFuncDestroyBuffer,
    WebGPUCmdFuncResizeBuffer,
    WebGPUCmdFuncUpdateBuffer,
} from './webgpu-commands';
import { IWebGPUGPUBuffer as IWebGPUBuffer } from './webgpu-gpu-objects';

export class WebGPUBuffer extends Buffer {
    get gpuBuffer (): IWebGPUBuffer {
        if (this._gpuBuffer && this._parentBuffer) {
            const parent = this._parentBuffer.gpuBuffer;
            this._gpuBuffer.gpuBuffer = parent?.gpuBuffer ?? null;
            this._gpuBuffer.gpuOffset = (parent?.gpuOffset ?? 0) + this._viewOffset;
        }
        return this._gpuBuffer!;
    }

    private _gpuBuffer: IWebGPUBuffer | null = null;
    private _indirectBuffer: IndirectBuffer | null = null;
    private _hasChange: boolean = false;
    private _resourceVersion = 1;
    private _parentBuffer: WebGPUBuffer | null = null;
    private _viewOffset = 0;

    public get resourceVersion (): number {
        return this._parentBuffer ? this._resourceVersion + this._parentBuffer.resourceVersion : this._resourceVersion;
    }

    get hasChange (): boolean {
        return this._hasChange || (this._parentBuffer?.hasChange ?? false);
    }
    public resetChange (): void {
        this._hasChange = false;
    }
    public initialize (info: Readonly<BufferInfo> | Readonly<BufferViewInfo>): void {
        const previousVersion = this.resourceVersion;
        if ('buffer' in info) { // buffer view
            // validate: webGPU buffer offset must be 256 bytes aligned
            // which can be guaranteed by WebGPUDevice::uboOffsetAligned
            this._isBufferView = true;

            const buffer = this._parentBuffer = info.buffer as WebGPUBuffer;
            const parent = buffer.gpuBuffer;
            this._viewOffset = info.offset;

            this._usage = buffer.usage;
            this._memUsage = buffer.memUsage;
            this._size = this._stride = info.range;
            this._count = 1;
            this._flags = buffer.flags;

            this._gpuBuffer = {
                usage: this._usage,
                memUsage: this._memUsage,
                size: this._size,
                stride: this._stride,
                buffer: null,
                indirects: parent.indirects,
                gpuTarget: parent.gpuTarget,
                gpuBuffer: parent.gpuBuffer,
                gpuOffset: parent.gpuOffset + info.offset,
                flags: this._flags,
                drawIndirectByIndex: false,
            };
        } else { // native buffer
            this._isBufferView = false;
            this._parentBuffer = null;
            this._usage = info.usage;
            this._memUsage = info.memUsage;
            this._size = info.size;
            this._stride = Math.max(info.stride || this._size, 1);
            this._count = this._size / this._stride;
            this._flags = info.flags;

            if (this._usage & BufferUsageBit.INDIRECT) {
                this._indirectBuffer = new IndirectBuffer();
            }

            this._gpuBuffer = {
                usage: this._usage,
                memUsage: this._memUsage,
                size: this._size,
                stride: this._stride,
                buffer: null,
                indirects: [],
                gpuTarget: 0,
                flags: this._flags,
                gpuBuffer: null,
                gpuOffset: 0,
                drawIndirectByIndex: false,
            };

            if (info.usage & BufferUsageBit.INDIRECT) {
                this._gpuBuffer.indirects = this._indirectBuffer!.drawInfos;
            }
            const device = WebGPUDeviceManager.instance;
            WebGPUCmdFuncCreateBuffer(device, this._gpuBuffer);

            device.memoryStatus.bufferSize += this._size;
        }
        this._resourceVersion = Math.max(this._resourceVersion, previousVersion - (this._parentBuffer?.resourceVersion ?? 0)) + 1;
    }

    public destroy (): void {
        ++this._resourceVersion;
        if (this._gpuBuffer) {
            if (!this._isBufferView) {
                const device = WebGPUDeviceManager.instance;
                WebGPUCmdFuncDestroyBuffer(device, this._gpuBuffer);
                device.memoryStatus.bufferSize -= this._size;
            }
            this._hasChange = true;
            this._gpuBuffer = null;
        }
    }

    public resize (size: number): void {
        if (this._isBufferView) {
            warnID(16379);
            return;
        }

        const oldSize = this._size;
        if (oldSize === size) { return; }

        this._size = size;
        this._count = this._size / this._stride;
        this._hasChange = true;
        if (this._gpuBuffer) {
            this._gpuBuffer.size = this._size;
            const device = WebGPUDeviceManager.instance;
            if (this._size > 0) {
                WebGPUCmdFuncResizeBuffer(device, this._gpuBuffer);
            }
            ++this._resourceVersion;
            device.memoryStatus.bufferSize += this._size - oldSize;
        }
    }

    public update (buffer: BufferSource, size?: number): void {
        if (this._isBufferView) {
            warnID(16380);
            return;
        }

        const buffSize = ((this._usage & BufferUsageBit.INDIRECT) && 'drawInfos' in buffer) ? 0 : (size ?? (buffer as ArrayBuffer).byteLength);
        if (this._size < buffSize) {
            this.resize(buffSize);
        }
        this._hasChange = true;
        const device = WebGPUDeviceManager.instance;
        WebGPUCmdFuncUpdateBuffer(device, this._gpuBuffer!, buffer, 0, buffSize);
    }
}
