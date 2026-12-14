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

import { UBOLocalEnum } from '../define';

export interface ILocalUniformModel {
    readonly scene: object | null;
    readonly localDataUpdated: boolean;
    readonly localDataVersion?: number;
    syncLocalData (force?: boolean): Float32Array;
}

export interface WebGPULocalUniformPoolOptions {
    readonly initialCapacity?: number;
    readonly idleFrames?: number;
    readonly maxSlotGap?: number;
}

const UNIFORM_BUFFER_USAGE = 0x0040 | 0x0008;

export class WebGPULocalUniformPool {
    public readonly stride: number;
    public readonly bindingSize: number = UBOLocalEnum.SIZE;

    private readonly _floatsPerSlot: number;
    private readonly _idleFrames: number;
    private readonly _maxSlotGap: number;
    private readonly _maxSlots: number;
    private readonly _entries = new Map<ILocalUniformModel, { slot: number; lastSerial: number; dataVersion: number }>();
    private readonly _freeSlots: number[] = [];
    private readonly _pendingDestroyBuffers: GPUBuffer[] = [];
    private _gpuBuffer: GPUBuffer;
    private _cpuData: Float32Array;
    private _dirtyBits: Uint32Array;
    private _capacity: number;
    private _count = 0;
    private _serial = 0;
    private _version = 1;
    private _dirty = false;
    private _fullUploadPending = false;

    constructor (private readonly _device: GPUDevice, options?: WebGPULocalUniformPoolOptions) {
        const { initialCapacity = 1024, idleFrames = 300, maxSlotGap = 16 } = options ?? {};
        const alignment = Math.max(256, _device.limits?.minUniformBufferOffsetAlignment ?? 256);
        const maxBufferSize = _device.limits?.maxBufferSize ?? (256 * 1024 * 1024);
        this.stride = Math.ceil(UBOLocalEnum.SIZE / alignment) * alignment;
        this._floatsPerSlot = this.stride >> 2;
        this._idleFrames = idleFrames;
        this._maxSlotGap = maxSlotGap;
        this._maxSlots = Math.floor(maxBufferSize / this.stride);
        this._capacity = Math.max(1, Math.min(initialCapacity, this._maxSlots));
        this._gpuBuffer = this._createBuffer(this._capacity);
        this._cpuData = new Float32Array(this._capacity * this._floatsPerSlot);
        this._dirtyBits = new Uint32Array(Math.ceil(this._capacity / 32));
    }

    public get gpuBuffer (): GPUBuffer {
        return this._gpuBuffer;
    }

    public get version (): number {
        return this._version;
    }

    public get capacity (): number {
        return this._capacity;
    }

    public get activeCount (): number {
        return this._entries.size;
    }

    public beginFrame (serial: number): void {
        this._serial = serial;
    }

    public syncModel (model: ILocalUniformModel): number {
        const entry = this._entries.get(model);
        if (entry) {
            entry.lastSerial = this._serial;
            const currentVersion = model.localDataVersion;
            if (model.localDataUpdated || (currentVersion !== undefined && entry.dataVersion !== currentVersion)) {
                this._writeLocalData(entry.slot, model.syncLocalData(false));
                entry.dataVersion = model.localDataVersion ?? entry.dataVersion;
            }
            return entry.slot * this.stride;
        }

        let slot = this._freeSlots.pop();
        if (slot === undefined) {
            if (this._count === this._capacity) {
                if (this._capacity >= this._maxSlots) return -1;
                this._resize(Math.min(this._capacity * 2, this._maxSlots));
            }
            slot = this._count++;
        }
        const data = model.syncLocalData(true);
        this._entries.set(model, { slot, lastSerial: this._serial, dataVersion: model.localDataVersion ?? 0 });
        this._writeLocalData(slot, data);
        return slot * this.stride;
    }

    public getDynamicOffset (model: ILocalUniformModel): number {
        const entry = this._entries.get(model);
        if (!entry) return -1;
        if (model.localDataUpdated || (model.localDataVersion !== undefined && entry.dataVersion !== model.localDataVersion)) {
            return -1;
        }
        return entry.slot * this.stride;
    }

    public flush (): void {
        if (!this._dirty) return;
        this._dirty = false;
        if (this._fullUploadPending) {
            this._uploadRange(0, this._count - 1);
            this._fullUploadPending = false;
            this._dirtyBits.fill(0);
            return;
        }

        let first = -1;
        let last = -1;
        for (let word = 0; word < this._dirtyBits.length; ++word) {
            let bits = this._dirtyBits[word];
            if (bits === 0) continue;
            this._dirtyBits[word] = 0;
            const base = word * 32;
            do {
                const fullWord = bits === 0xffffffff;
                const slot = fullWord ? base : base + 31 - Math.clz32(bits & -bits);
                if (first === -1 || slot - last > this._maxSlotGap) {
                    if (first !== -1) this._uploadRange(first, last);
                    first = slot;
                }
                last = fullWord ? base + 31 : slot;
                bits = fullWord ? 0 : bits & (bits - 1);
            } while (bits !== 0);
        }
        if (first !== -1) this._uploadRange(first, last);
    }

    public endFrameSweep (): void {
        this._destroyPendingBuffers();
        for (const [model, entry] of this._entries) {
            if (model.scene === null || model.scene === undefined || this._serial - entry.lastSerial > this._idleFrames) {
                this._entries.delete(model);
                this._freeSlots.push(entry.slot);
            }
        }
    }

    public release (): void {
        this._gpuBuffer.destroy();
        this._destroyPendingBuffers();
        this._entries.clear();
        this._freeSlots.length = 0;
        this._count = 0;
        this._dirty = false;
        this._fullUploadPending = false;
        this._dirtyBits.fill(0);
    }

    private _createBuffer (capacity: number): GPUBuffer {
        return this._device.createBuffer({ size: capacity * this.stride, usage: UNIFORM_BUFFER_USAGE, label: 'WebGPULocalUniformPool' });
    }

    private _writeLocalData (slot: number, data: Float32Array): void {
        if (data.length === UBOLocalEnum.COUNT) {
            this._cpuData.set(data, slot * this._floatsPerSlot);
        } else {
            this._cpuData.set(data.subarray(0, UBOLocalEnum.COUNT), slot * this._floatsPerSlot);
        }
        this._dirtyBits[slot >> 5] |= 1 << (slot & 31);
        this._dirty = true;
    }

    private _uploadRange (first: number, last: number): void {
        const offset = first * this.stride;
        const size = (Math.min(last, this._count - 1) - first + 1) * this.stride;
        this._device.queue.writeBuffer(this._gpuBuffer, offset, this._cpuData.buffer, offset, size);
    }

    private _resize (newCapacity: number): void {
        const cpuData = new Float32Array(newCapacity * this._floatsPerSlot);
        cpuData.set(this._cpuData);
        const dirtyBits = new Uint32Array(Math.ceil(newCapacity / 32));

        const gpuBuffer = this._createBuffer(newCapacity);
        this._pendingDestroyBuffers.push(this._gpuBuffer);
        this._gpuBuffer = gpuBuffer;
        this._cpuData = cpuData;
        this._dirtyBits = dirtyBits;
        this._dirty = this._count > 0;
        this._fullUploadPending = this._dirty;
        this._capacity = newCapacity;
        ++this._version;
    }

    private _destroyPendingBuffers (): void {
        for (const buffer of this._pendingDestroyBuffers) buffer.destroy();
        this._pendingDestroyBuffers.length = 0;
    }
}
