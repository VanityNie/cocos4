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
import { bumpWebGPUResourceEpoch, WebGPUDeviceManager } from './define';
import {
    WebGPUCmdFuncCreateBuffer,
    WebGPUCmdFuncDestroyBuffer,
    WebGPUCmdFuncResizeBuffer,
    WebGPUCmdFuncUpdateBuffer,
} from './webgpu-commands';
import { IWebGPUGPUBuffer as IWebGPUBuffer } from './webgpu-gpu-objects';

const MAX_POOLED_UNIFORM_SIZE = 4096;
const UNIFORM_SLAB_SIZE = 2 * 1024 * 1024;
const UNIFORM_SLAB_USAGE = 0x40 | 0x08; // UNIFORM | COPY_DST
const UNIFORM_POOL_EXCLUDED_USAGE = BufferUsageBit.STORAGE | BufferUsageBit.VERTEX
    | BufferUsageBit.INDEX | BufferUsageBit.INDIRECT | BufferUsageBit.TRANSFER_SRC;

interface UniformBufferSlab {
    gpuBuffer: GPUBuffer;
    slotSize: number;
    nextOffset: number;
    freeOffsets: number[];
    cpuData: Uint8Array;
    dirtyMin: number;
    dirtyMax: number;
    isDirty: boolean;
}

const uniformBufferPools = new WeakMap<GPUDevice, Map<number, UniformBufferSlab[]>>();
const dirtyUniformSlabs = new WeakMap<GPUDevice, UniformBufferSlab[]>();
const batchedUniformDevices = new WeakSet<GPUDevice>();
const uniformUploadScratch = new Uint8Array(MAX_POOLED_UNIFORM_SIZE);

function markUniformSlabDirty (device: GPUDevice, slab: UniformBufferSlab, start: number, end: number): void {
    if (start < slab.dirtyMin) slab.dirtyMin = start;
    if (end > slab.dirtyMax) slab.dirtyMax = end;
    if (!slab.isDirty) {
        slab.isDirty = true;
        let list = dirtyUniformSlabs.get(device);
        if (!list) {
            list = [];
            dirtyUniformSlabs.set(device, list);
        }
        list.push(slab);
    }
}

export function enableWebGPUSmallUBOBatching (device: GPUDevice, enabled: boolean): void {
    if (enabled) {
        batchedUniformDevices.add(device);
    } else {
        flushWebGPUSmallUBOPool(device);
        batchedUniformDevices.delete(device);
    }
}

export function flushWebGPUSmallUBOPool (device: GPUDevice): void {
    const list = dirtyUniformSlabs.get(device);
    if (!list || list.length === 0) return;
    const queue = device.queue;
    for (let i = 0; i < list.length; ++i) {
        const slab = list[i];
        if (slab.cpuData && slab.dirtyMax > slab.dirtyMin) {
            queue.writeBuffer(slab.gpuBuffer, slab.dirtyMin, slab.cpuData, slab.dirtyMin, slab.dirtyMax - slab.dirtyMin);
        }
        slab.dirtyMin = UNIFORM_SLAB_SIZE;
        slab.dirtyMax = 0;
        slab.isDirty = false;
    }
    list.length = 0;
}

function getUniformSlotSize (device: GPUDevice, size: number): number {
    const alignment = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256);
    const bucketSize = 2 ** Math.ceil(Math.log2(size));
    return Math.ceil(bucketSize / alignment) * alignment;
}

export class WebGPUBuffer extends Buffer {
    get gpuBuffer (): IWebGPUBuffer {
        return this._gpuBuffer!;
    }

    private _gpuBuffer: IWebGPUBuffer | null = null;
    private _uniformSlab: UniformBufferSlab | null = null;
    private _indirectBuffer: IndirectBuffer | null = null;
    private _hasChange: boolean = false;
    get hasChange (): boolean {
        return this._hasChange;
    }
    public resetChange (): void {
        this._hasChange = false;
    }
    public initialize (info: Readonly<BufferInfo> | Readonly<BufferViewInfo>): void {
        if ('buffer' in info) { // buffer view
            // validate: webGPU buffer offset must be 256 bytes aligned
            // which can be guaranteed by WebGPUDevice::uboOffsetAligned
            this._isBufferView = true;

            const buffer = info.buffer as WebGPUBuffer;

            this._usage = buffer.usage;
            this._memUsage = buffer.memUsage;
            this._size = this._stride = Math.ceil(info.range / 4.0) * 4;
            this._count = 1;
            this._flags = buffer.flags;

            this._gpuBuffer = {
                usage: this._usage,
                memUsage: this._memUsage,
                size: this._size,
                stride: this._stride,
                buffer: null,
                indirects: buffer.gpuBuffer.indirects,
                gpuTarget: buffer.gpuBuffer.gpuTarget,
                gpuBuffer: buffer.gpuBuffer.gpuBuffer,
                gpuOffset: buffer.gpuBuffer.gpuOffset + info.offset,
                flags: this._flags,
                drawIndirectByIndex: false,
            };
        } else { // native buffer
            this._usage = info.usage;
            this._memUsage = info.memUsage;
            this._size = Math.ceil(info.size / 4.0) * 4;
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
            const nativeDevice = device.nativeDevice;
            const globals = globalThis as { __COCOS_WEBGPU_DISABLE_UBO_POOL__?: boolean };
            if (nativeDevice && this._size > 0 && this._size <= MAX_POOLED_UNIFORM_SIZE
                && (this._usage & BufferUsageBit.UNIFORM) !== 0 && (this._usage & UNIFORM_POOL_EXCLUDED_USAGE) === 0
                && globals.__COCOS_WEBGPU_DISABLE_UBO_POOL__ !== true) {
                this._allocateUniformSlot(nativeDevice, this._gpuBuffer, getUniformSlotSize(nativeDevice, this._size));
            } else {
                WebGPUCmdFuncCreateBuffer(device, this._gpuBuffer);
            }

            device.memoryStatus.bufferSize += this._size;
        }
        bumpWebGPUResourceEpoch();
    }

    public destroy (): void {
        if (this._gpuBuffer) {
            if (!this._isBufferView) {
                const device = WebGPUDeviceManager.instance;
                if (this._uniformSlab) {
                    this._uniformSlab.freeOffsets.push(this._gpuBuffer.gpuOffset);
                    this._uniformSlab = null;
                } else {
                    WebGPUCmdFuncDestroyBuffer(device, this._gpuBuffer);
                }
                device.memoryStatus.bufferSize -= this._size;
            }
            this._hasChange = true;
            this._gpuBuffer = null;
            bumpWebGPUResourceEpoch();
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
            const device = WebGPUDeviceManager.instance;
            this._gpuBuffer.size = this._size;
            const oldSlab = this._uniformSlab;
            if (oldSlab) {
                const nativeDevice = device.nativeDevice!;
                const slotSize = size > 0 && size <= MAX_POOLED_UNIFORM_SIZE ? getUniformSlotSize(nativeDevice, size) : 0;
                if (slotSize !== oldSlab.slotSize) {
                    const oldOffset = this._gpuBuffer.gpuOffset;
                    if (slotSize > 0) {
                        this._allocateUniformSlot(nativeDevice, this._gpuBuffer, slotSize);
                    } else {
                        WebGPUCmdFuncCreateBuffer(device, this._gpuBuffer);
                        this._gpuBuffer.gpuOffset = 0;
                        this._uniformSlab = null;
                    }
                    oldSlab.freeOffsets.push(oldOffset);
                }
            } else if (this._size > 0) {
                WebGPUCmdFuncResizeBuffer(device, this._gpuBuffer);
            }
            device.memoryStatus.bufferSize += this._size - oldSize;
        }
        bumpWebGPUResourceEpoch();
    }

    public update (buffer: BufferSource, size?: number): void {
        if (this._isBufferView) {
            warnID(16380);
            return;
        }

        const data = buffer as ArrayBuffer | ArrayBufferView;
        let buffSize: number;
        if (size !== undefined) {
            buffSize = size;
        } else if (this._usage & BufferUsageBit.INDIRECT) {
            buffSize = 0;
        } else {
            buffSize = data.byteLength;
        }
        // Make sure buffSize is a multiple of 4
        buffSize = Math.ceil(buffSize / 4.0) * 4;
        if (this.size < buffSize) {
            this.resize(buffSize);
        }
        this._hasChange = true;
        const device = WebGPUDeviceManager.instance;

        if (this._uniformSlab) {
            const { gpuBuffer, gpuOffset } = this._gpuBuffer!;
            const nativeDevice = device.nativeDevice!;
            const slab = this._uniformSlab;
            const cpuData = slab.cpuData;
            const view = ArrayBuffer.isView(data) ? data : null;
            const srcBytes = view ? view.buffer : data as ArrayBuffer;
            const srcOffset = view ? view.byteOffset : 0;
            const copyLen = Math.min(data.byteLength, buffSize);
            cpuData.set(new Uint8Array(srcBytes, srcOffset, copyLen), gpuOffset);
            if (copyLen < buffSize) {
                cpuData.fill(0, gpuOffset + copyLen, gpuOffset + buffSize);
            }
            if (batchedUniformDevices.has(nativeDevice)) {
                markUniformSlabDirty(nativeDevice, slab, gpuOffset, gpuOffset + buffSize);
            } else {
                nativeDevice.queue.writeBuffer(gpuBuffer!, gpuOffset, cpuData, gpuOffset, buffSize);
            }
            return;
        }

        WebGPUCmdFuncUpdateBuffer(
            device,
            this._gpuBuffer!,
            buffer,
            0,
            buffSize,
        );
    }

    private _allocateUniformSlot (device: GPUDevice, gpuBuffer: IWebGPUBuffer, slotSize: number): void {
        let buckets = uniformBufferPools.get(device);
        if (!buckets) {
            buckets = new Map();
            uniformBufferPools.set(device, buckets);
        }
        let slabs = buckets.get(slotSize);
        if (!slabs) {
            slabs = [];
            buckets.set(slotSize, slabs);
        }
        let slab = slabs.find((entry) => entry.freeOffsets.length > 0 || entry.nextOffset + slotSize <= UNIFORM_SLAB_SIZE);
        if (!slab) {
            slab = {
                gpuBuffer: device.createBuffer({ size: UNIFORM_SLAB_SIZE, usage: UNIFORM_SLAB_USAGE }),
                slotSize,
                nextOffset: 0,
                freeOffsets: [],
                cpuData: new Uint8Array(UNIFORM_SLAB_SIZE),
                dirtyMin: UNIFORM_SLAB_SIZE,
                dirtyMax: 0,
                isDirty: false,
            };
            slabs.push(slab);
        }

        let offset = slab.freeOffsets.pop();
        if (offset === undefined) {
            offset = slab.nextOffset;
            slab.nextOffset += slotSize;
        } else {
            // 清零已回收的槽位，保证新缓冲区的初始内容为零。
            const clearSize = Math.min(slotSize, MAX_POOLED_UNIFORM_SIZE);
            slab.cpuData.fill(0, offset, offset + clearSize);
            if (batchedUniformDevices.has(device)) {
                markUniformSlabDirty(device, slab, offset, offset + clearSize);
            } else {
                device.queue.writeBuffer(slab.gpuBuffer, offset, slab.cpuData, offset, clearSize);
            }
        }
        this._uniformSlab = slab;
        gpuBuffer.gpuBuffer = slab.gpuBuffer;
        gpuBuffer.gpuOffset = offset;
        gpuBuffer.gpuTarget = UNIFORM_SLAB_USAGE;
    }
}
