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

import type { WebGPUCapabilities } from './webgpu-capabilities';
import type { WebGPURenderTargetSignature } from './webgpu-pipeline-cache';

export interface IWebGPUResourceHost {
    readonly device: GPUDevice;
    readonly capabilities?: WebGPUCapabilities;
    uidOf (obj: object): number;
}

export interface WebGPUTextureDesc {
    readonly width: number;
    readonly height: number;
    readonly depthOrArrayLayers?: number;
    readonly dimension?: GPUTextureDimension;
    readonly format: GPUTextureFormat;
    readonly mipLevelCount?: number;
    readonly sampleCount?: number;
    readonly usage: GPUTextureUsageFlags;
    readonly viewFormats?: readonly GPUTextureFormat[];
    readonly label?: string;
}

export interface WebGPUBufferDesc {
    readonly size: number;
    readonly usage: GPUBufferUsageFlags;
    readonly label?: string;
}

export type WebGPUTextureViewRole = 'color-attachment' | 'resolve-target' | 'depth-attachment' | 'sampled' | 'storage';

export interface WebGPUTextureViewOptions {
    readonly role?: WebGPUTextureViewRole;
    readonly format?: GPUTextureFormat;
    readonly dimension?: GPUTextureViewDimension;
    readonly aspect?: GPUTextureAspect;
    readonly baseMipLevel?: number;
    readonly mipLevelCount?: number;
    readonly baseArrayLayer?: number;
    readonly arrayLayerCount?: number;
    readonly plane?: number;
}

export interface WebGPUColorAttachmentDesc {
    readonly texture: GPUTexture;
    readonly resolveTarget?: GPUTexture | null;
    readonly viewOptions?: WebGPUTextureViewOptions;
    readonly resolveViewOptions?: WebGPUTextureViewOptions;
    readonly loadOp: GPULoadOp;
    readonly storeOp: GPUStoreOp;
    readonly clearValue?: GPUColorDict;
    readonly depthSlice?: number;
    readonly isTransientLastUse?: boolean;
}

export interface WebGPUDepthStencilAttachmentDesc {
    readonly texture: GPUTexture;
    readonly viewOptions?: WebGPUTextureViewOptions;
    readonly depthLoadOp?: GPULoadOp;
    readonly depthStoreOp?: GPUStoreOp;
    readonly depthClearValue?: number;
    readonly depthReadOnly?: boolean;
    readonly stencilLoadOp?: GPULoadOp;
    readonly stencilStoreOp?: GPUStoreOp;
    readonly stencilClearValue?: number;
    readonly stencilReadOnly?: boolean;
    readonly isTransientLastUse?: boolean;
}

export interface WebGPURenderPassBuildResult {
    readonly descriptor: GPURenderPassDescriptor;
    readonly targetSignature: WebGPURenderTargetSignature;
    readonly width: number;
    readonly height: number;
}

export interface WebGPUResourceTableStats {
    texturesCreated: number;
    texturesAliased: number;
    texturesSameResourceHits: number;
    buffersCreated: number;
    buffersAliased: number;
    ttlEvictions: number;
    budgetEvictions: number;
    idleTextures: number;
    idleBuffers: number;
    estimatedIdleBytes: number;
}

const MIN_BUFFER_BUCKET_BYTES = 256;
const DEFAULT_MAX_IDLE_BYTES = 64 * 1024 * 1024;

type Resource = GPUTexture | GPUBuffer;
type IdleCount = 'idleTextures' | 'idleBuffers';

interface NamedResource<T extends Resource> {
    readonly resource: T;
    readonly byteOffset?: number;
    logicalByteSize?: number;
}

interface ManagedEntry<T extends Resource> extends NamedResource<T> {
    readonly key: string;
}

interface PoolEntry<T extends Resource> extends ManagedEntry<T> {
    readonly bytes: number;
    readonly idleCount: IdleCount;
    readonly names: Set<string>;
    readonly evict: () => void;
    frameLastUse: number;
    lastSerial: number;
    lastAccess: number;
}

interface ResourceStore<T extends Resource> {
    readonly frame: Map<string, NamedResource<T>>;
    readonly external: Set<T>;
    readonly persistent: Map<string, ManagedEntry<T>>;
    readonly buckets: Map<string, PoolEntry<T>[]>;
    readonly lastAssigned: Map<string, PoolEntry<T>>;
    readonly notifyEviction: (resource: T) => void;
    readonly idleCount: IdleCount;
}

type TextureViewEntry = GPUTextureViewDescriptor & { view: GPUTextureView; lastUsedSerial: number };

function resourceStore<T extends Resource> (idleCount: IdleCount, notifyEviction: (resource: T) => void): ResourceStore<T> {
    return {
        frame: new Map(), external: new Set(), persistent: new Map(), buckets: new Map(), lastAssigned: new Map(), notifyEviction, idleCount,
    };
}

function textureKey (desc: WebGPUTextureDesc): string {
    const { viewFormats } = desc;
    const views = !viewFormats?.length ? '' : viewFormats.length === 1 ? viewFormats[0] : [...viewFormats].sort().join(',');
    return `${desc.dimension ?? '2d'}:${desc.format}:${desc.width}x${desc.height}x${desc.depthOrArrayLayers ?? 1}`
        + `:${desc.mipLevelCount ?? 1}:${desc.sampleCount ?? 1}:${desc.usage}:${views}`;
}

function estimateTextureByteSize (desc: WebGPUTextureDesc): number {
    const { format } = desc;
    let blockWidth = 1;
    let blockHeight = 1;
    let blockBytes = 4;
    if (format.startsWith('astc-')) {
        const [, width, height] = format.split(/[-x]/, 3);
        blockWidth = Number(width);
        blockHeight = Number(height);
        blockBytes = 16;
    } else if (/^(bc[1-7]|etc2-|eac-)/.test(format)) {
        blockWidth = 4;
        blockHeight = 4;
        blockBytes = /^(bc[14]-|etc2-rgb8|eac-r11)/.test(format) ? 8 : 16;
    } else if (format === 'stencil8') {
        blockBytes = 1;
    } else if (format === 'depth16unorm') {
        blockBytes = 2;
    } else if (format === 'depth32float-stencil8') {
        blockBytes = 8;
    } else {
        const channels = /^(rgba|rg|r)(8|16|32)/.exec(format);
        if (channels) blockBytes = channels[1].length * Number(channels[2]) / 8;
    }

    let width = desc.width;
    let height = desc.height;
    let layers = desc.depthOrArrayLayers ?? 1;
    let blocks = 0;
    for (let i = 0, levels = desc.mipLevelCount ?? 1; i < levels; ++i) {
        blocks += Math.ceil(width / blockWidth) * Math.ceil(height / blockHeight) * layers;
        width = Math.max(1, Math.floor(width / 2));
        height = Math.max(1, Math.floor(height / 2));
        if (desc.dimension === '3d') layers = Math.max(1, Math.floor(layers / 2));
    }
    return blocks * blockBytes * (desc.sampleCount ?? 1);
}

function isCombinedDepthStencil (format: GPUTextureFormat): boolean {
    return format === 'depth24plus-stencil8' || format === 'depth32float-stencil8';
}

function selectStoreOp (op: GPUStoreOp, lastUse: boolean | undefined): GPUStoreOp {
    return lastUse === true && op === 'store' ? 'discard' : op;
}

function isOlder (a: PoolEntry<Resource>, b: PoolEntry<Resource>): boolean {
    return a.lastSerial < b.lastSerial || (a.lastSerial === b.lastSerial && a.lastAccess < b.lastAccess);
}

export class WebGPUResourceTable {
    public onTextureEvict: ((texture: GPUTexture, uid: number) => void) | null = null;
    public onViewEvict: ((view: GPUTextureView, uid: number) => void) | null = null;
    public onBufferEvict: ((buffer: GPUBuffer, uid: number) => void) | null = null;

    public readonly stats: WebGPUResourceTableStats = {
        texturesCreated: 0, texturesAliased: 0, texturesSameResourceHits: 0, buffersCreated: 0, buffersAliased: 0,
        ttlEvictions: 0, budgetEvictions: 0, idleTextures: 0, idleBuffers: 0, estimatedIdleBytes: 0,
    };

    private readonly _textures = resourceStore<GPUTexture>('idleTextures', (texture) => this._evictTexture(texture));
    private readonly _buffers = resourceStore<GPUBuffer>('idleBuffers', (buffer) => this.onBufferEvict?.(buffer, this._host.uidOf(buffer)));
    private readonly _leased: PoolEntry<Resource>[] = [];
    private readonly _idle = new Set<PoolEntry<Resource>>();
    private readonly _ownedTextures = new WeakSet<GPUTexture>();
    private readonly _textureViews = new Map<number, { texture: GPUTexture; views: TextureViewEntry[] }>();
    private readonly _colorSlots: GPURenderPassColorAttachment[] = [];
    private readonly _colorAttachments: GPURenderPassColorAttachment[] = [];
    private readonly _targetSignature = {
        colorFormats: [] as GPUTextureFormat[], depthStencilFormat: null as GPUTextureFormat | null, sampleCount: 1,
        depthReadOnly: false, stencilReadOnly: false,
    };
    private readonly _passDescriptor: GPURenderPassDescriptor = { colorAttachments: this._colorAttachments };
    private readonly _passResult = { descriptor: this._passDescriptor, targetSignature: this._targetSignature, width: 0, height: 0 };
    private _depthStencilAttachment: GPURenderPassDepthStencilAttachment | undefined;
    private _serial = 0;
    private _access = 0;

    constructor (private readonly _host: IWebGPUResourceHost) {}

    public get serial (): number {
        return this._serial;
    }

    public beginFrame (serial = this._serial + 1): void {
        this.resetFrameLeases();
        this._clearFrameNames();
        this._serial = serial;
        const stats = this.stats;
        stats.texturesCreated = stats.texturesAliased = stats.texturesSameResourceHits = 0;
        stats.buffersCreated = stats.buffersAliased = stats.ttlEvictions = stats.budgetEvictions = 0;
    }

    public importTexture (name: string, texture: GPUTexture): GPUTexture {
        this._textures.external.add(texture);
        this._textures.frame.set(name, { resource: texture });
        return texture;
    }

    public importBuffer (name: string, buffer: GPUBuffer, byteOffset = 0, logicalByteSize = Math.max(0, buffer.size - byteOffset)): GPUBuffer {
        this._buffers.external.add(buffer);
        this._buffers.frame.set(name, { resource: buffer, byteOffset, logicalByteSize });
        return buffer;
    }

    public invalidateExternalTexture (_name: string, texture: GPUTexture): void {
        this._invalidateExternal(this._textures, texture);
    }

    public invalidateExternalBuffer (_name: string, buffer: GPUBuffer): void {
        this._invalidateExternal(this._buffers, buffer);
    }

    public acquirePersistentTexture (name: string, desc: WebGPUTextureDesc): GPUTexture {
        const key = textureKey(desc);
        const prev = this._textures.persistent.get(name);
        if (prev?.key === key) return prev.resource;
        this.removePersistentTexture(name);
        const resource = this._createTexture(desc);
        this._textures.persistent.set(name, { key, resource });
        return resource;
    }

    public acquirePersistentBuffer (name: string, desc: WebGPUBufferDesc): GPUBuffer {
        const size = Math.max(4, desc.size);
        const key = `${desc.usage}:${size}`;
        const prev = this._buffers.persistent.get(name);
        if (prev?.key === key) {
            prev.logicalByteSize = desc.size;
            return prev.resource;
        }
        this.removePersistentBuffer(name);
        const resource = this._createBuffer(desc, size);
        this._buffers.persistent.set(name, { key, resource, logicalByteSize: desc.size });
        return resource;
    }

    public removePersistentTexture (name: string): void {
        this._removePersistent(this._textures, name);
    }

    public removePersistentBuffer (name: string): void {
        this._removePersistent(this._buffers, name);
    }

    public acquireTransientTexture (name: string, desc: WebGPUTextureDesc, firstUse: number, lastUse: number): GPUTexture {
        const store = this._textures;
        const key = textureKey(desc);
        const prev = store.lastAssigned.get(name);
        const start = Math.max(0, firstUse);
        let entry = this._findAvailable(store, key, prev, start);
        if (entry) {
            ++this.stats.texturesAliased;
            if (entry === prev) ++this.stats.texturesSameResourceHits;
        } else {
            entry = this._addPooled(store, key, this._createTexture(desc), estimateTextureByteSize(desc));
        }
        return this._lease(store, name, entry, prev, Math.max(start, lastUse));
    }

    public acquireTransientBuffer (name: string, desc: WebGPUBufferDesc, firstUse: number, lastUse: number): GPUBuffer {
        const store = this._buffers;
        const maxBufferSize = (this._host.capabilities ?? this._host.device.limits)?.maxBufferSize;
        let size = 2 ** Math.ceil(Math.log2(Math.max(MIN_BUFFER_BUCKET_BYTES, desc.size)));
        if (maxBufferSize !== undefined && desc.size <= maxBufferSize) size = Math.min(size, maxBufferSize);
        const key = `${desc.usage}:${size}`;
        const prev = store.lastAssigned.get(name);
        const start = Math.max(0, firstUse);
        let entry = this._findAvailable(store, key, prev, start);
        if (entry) ++this.stats.buffersAliased;
        else entry = this._addPooled(store, key, this._createBuffer(desc, size), size);
        return this._lease(store, name, entry, prev, Math.max(start, lastUse), desc.size);
    }

    public getTexture (name: string): GPUTexture | null {
        return (this._textures.frame.get(name) ?? this._textures.persistent.get(name))?.resource ?? null;
    }

    public getBuffer (name: string): GPUBuffer | null {
        return (this._buffers.frame.get(name) ?? this._buffers.persistent.get(name))?.resource ?? null;
    }

    public getBufferLogicalSize (name: string): number | null {
        return (this._buffers.frame.get(name) ?? this._buffers.persistent.get(name))?.logicalByteSize ?? null;
    }

    public getBufferSlice (name: string): { buffer: GPUBuffer; offset: number; size: number } | null {
        const entry = this._buffers.frame.get(name) ?? this._buffers.persistent.get(name);
        return entry ? { buffer: entry.resource, offset: entry.byteOffset ?? 0, size: entry.logicalByteSize! } : null;
    }

    public getTextureView (texture: GPUTexture, options?: WebGPUTextureViewOptions): GPUTextureView {
        return this._getView(texture, options, options?.role);
    }

    public getTextureViewByName (name: string, options?: WebGPUTextureViewOptions): GPUTextureView | null {
        const texture = this.getTexture(name);
        return texture ? this.getTextureView(texture, options) : null;
    }

    // 返回值由资源表复用，调用方应在构建下一次渲染通道前使用描述符。
    public buildRenderPassDescriptor (
        colors: readonly WebGPUColorAttachmentDesc[], depthStencil?: WebGPUDepthStencilAttachmentDesc | null, label?: string,
    ): WebGPURenderPassBuildResult {
        const signature = this._targetSignature;
        this._colorAttachments.length = signature.colorFormats.length = colors.length;
        for (let i = 0; i < colors.length; ++i) {
            const color = colors[i];
            const view = this._getView(color.texture, color.viewOptions, 'color-attachment');
            const slot = this._colorSlots[i] ?? (this._colorSlots[i] = { view, loadOp: color.loadOp, storeOp: color.storeOp });
            slot.view = view;
            slot.loadOp = color.loadOp;
            slot.storeOp = selectStoreOp(color.storeOp, color.isTransientLastUse);
            if (color.clearValue === undefined) delete slot.clearValue;
            else slot.clearValue = color.clearValue;
            if (color.depthSlice === undefined) delete slot.depthSlice;
            else slot.depthSlice = color.depthSlice;
            if (color.resolveTarget) slot.resolveTarget = this._getView(color.resolveTarget, color.resolveViewOptions, 'resolve-target');
            else delete slot.resolveTarget;
            this._colorAttachments[i] = slot;
            signature.colorFormats[i] = color.viewOptions?.format ?? color.texture.format;
        }
        const depthFormat = depthStencil ? depthStencil.viewOptions?.format ?? depthStencil.texture.format : null;
        const hasDepth = depthFormat !== null && depthFormat !== 'stencil8';
        const hasStencil = depthFormat !== null && (depthFormat === 'stencil8' || isCombinedDepthStencil(depthFormat));
        signature.depthStencilFormat = depthFormat;
        signature.depthReadOnly = hasDepth && depthStencil?.depthReadOnly === true;
        signature.stencilReadOnly = hasStencil && depthStencil?.stencilReadOnly === true;
        this._passDescriptor.label = label;
        if (depthStencil) {
            const view = this._getView(depthStencil.texture, depthStencil.viewOptions, 'depth-attachment');
            const slot = this._depthStencilAttachment ?? (this._depthStencilAttachment = { view });
            slot.view = view;
            if (hasDepth) slot.depthReadOnly = signature.depthReadOnly;
            else delete slot.depthReadOnly;
            if (hasStencil) slot.stencilReadOnly = signature.stencilReadOnly;
            else delete slot.stencilReadOnly;
            if (hasDepth && !signature.depthReadOnly) {
                slot.depthLoadOp = depthStencil.depthLoadOp ?? 'load';
                slot.depthStoreOp = selectStoreOp(depthStencil.depthStoreOp ?? 'store', depthStencil.isTransientLastUse);
                const clearValue = depthStencil.depthClearValue ?? (slot.depthLoadOp === 'clear' ? 1 : undefined);
                if (clearValue === undefined) delete slot.depthClearValue;
                else slot.depthClearValue = clearValue;
            } else {
                delete slot.depthLoadOp;
                delete slot.depthStoreOp;
                delete slot.depthClearValue;
            }
            if (hasStencil && !signature.stencilReadOnly) {
                slot.stencilLoadOp = depthStencil.stencilLoadOp ?? 'load';
                slot.stencilStoreOp = selectStoreOp(depthStencil.stencilStoreOp ?? 'store', depthStencil.isTransientLastUse);
                const clearValue = depthStencil.stencilClearValue ?? (slot.stencilLoadOp === 'clear' ? 0 : undefined);
                if (clearValue === undefined) delete slot.stencilClearValue;
                else slot.stencilClearValue = clearValue;
            } else {
                delete slot.stencilLoadOp;
                delete slot.stencilStoreOp;
                delete slot.stencilClearValue;
            }
            this._passDescriptor.depthStencilAttachment = slot;
        } else delete this._passDescriptor.depthStencilAttachment;

        const attachment = colors[0] ?? depthStencil;
        const texture = attachment?.texture;
        const mipScale = 2 ** (attachment?.viewOptions?.baseMipLevel ?? 0);
        signature.sampleCount = texture?.sampleCount ?? 1;
        this._passResult.width = texture ? Math.max(1, Math.floor(texture.width / mipScale)) : 0;
        this._passResult.height = texture ? Math.max(1, Math.floor(texture.height / mipScale)) : 0;
        return this._passResult;
    }

    public resetFrameLeases (): void {
        const stats = this.stats;
        for (const entry of this._leased) {
            entry.frameLastUse = -1;
            this._idle.add(entry);
            ++stats[entry.idleCount];
            stats.estimatedIdleBytes += entry.bytes;
        }
        this._leased.length = 0;
    }

    public endFrameSweep (maxIdleFrames = 20, maxIdleEntries = 16, maxIdleBytes = DEFAULT_MAX_IDLE_BYTES): void {
        this.resetFrameLeases();
        this._clearFrameNames();
        for (const [uid, { texture, views }] of this._textureViews) {
            if (this._ownedTextures.has(texture)) continue;
            for (let i = views.length - 1; i >= 0; --i) {
                const { view, lastUsedSerial } = views[i];
                if (this._serial - lastUsedSerial <= maxIdleFrames) continue;
                views.splice(i, 1);
                this.onViewEvict?.(view, this._host.uidOf(view));
            }
            if (!views.length) this._textureViews.delete(uid);
        }
        const stats = this.stats;
        for (const entry of this._idle) {
            if (this._serial - entry.lastSerial > maxIdleFrames) {
                entry.evict();
                ++stats.ttlEvictions;
            }
        }

        if (this._idle.size <= maxIdleEntries && stats.estimatedIdleBytes <= maxIdleBytes) return;
        const oldestFirst = Array.from(this._idle).sort((a, b) => a.lastSerial - b.lastSerial || a.lastAccess - b.lastAccess);
        for (const entry of oldestFirst) {
            entry.evict();
            ++stats.budgetEvictions;
            if (this._idle.size <= maxIdleEntries && stats.estimatedIdleBytes <= maxIdleBytes) break;
        }
    }

    public flushUnused (): void {
        for (const entry of this._idle) entry.evict();
    }

    public release (): void {
        this.beginFrame(0);
        this.flushUnused();
        for (const name of this._textures.persistent.keys()) this.removePersistentTexture(name);
        for (const name of this._buffers.persistent.keys()) this.removePersistentBuffer(name);
        for (const texture of this._textures.external) this._textures.notifyEviction(texture);
        for (const buffer of this._buffers.external) this._buffers.notifyEviction(buffer);
        this._textures.external.clear();
        this._buffers.external.clear();
        for (const { texture } of this._textureViews.values()) this._evictTexture(texture);
        this._colorSlots.length = this._colorAttachments.length = this._targetSignature.colorFormats.length = 0;
        this._depthStencilAttachment = undefined;
        delete this._passDescriptor.depthStencilAttachment;
        this._access = 0;
    }

    private _clearFrameNames (): void {
        this._textures.frame.clear();
        this._buffers.frame.clear();
    }

    private _createTexture (desc: WebGPUTextureDesc): GPUTexture {
        const texture = this._host.device.createTexture({
            size: { width: desc.width, height: desc.height, depthOrArrayLayers: desc.depthOrArrayLayers },
            dimension: desc.dimension,
            format: desc.format,
            mipLevelCount: desc.mipLevelCount,
            sampleCount: desc.sampleCount,
            usage: desc.usage,
            viewFormats: desc.viewFormats,
            label: desc.label,
        });
        this._ownedTextures.add(texture);
        ++this.stats.texturesCreated;
        return texture;
    }

    private _createBuffer (desc: WebGPUBufferDesc, size: number): GPUBuffer {
        const buffer = this._host.device.createBuffer({ size, usage: desc.usage, label: desc.label });
        ++this.stats.buffersCreated;
        return buffer;
    }

    private _invalidateExternal<T extends Resource> (store: ResourceStore<T>, resource: T): void {
        for (const [name, value] of store.frame) if (value.resource === resource) store.frame.delete(name);
        store.external.delete(resource);
        store.notifyEviction(resource);
    }

    private _removePersistent<T extends Resource> (store: ResourceStore<T>, name: string): void {
        const entry = store.persistent.get(name);
        if (!entry) return;
        store.persistent.delete(name);
        store.notifyEviction(entry.resource);
        entry.resource.destroy();
    }

    private _findAvailable<T extends Resource> (
        store: ResourceStore<T>, key: string, prev: PoolEntry<T> | undefined, firstUse: number,
    ): PoolEntry<T> | undefined {
        if (prev?.key === key && prev.frameLastUse < firstUse) return prev;
        const bucket = store.buckets.get(key);
        if (!bucket) return undefined;
        let idle: PoolEntry<T> | undefined;
        for (const entry of bucket) {
            if (entry.frameLastUse >= firstUse) continue;
            if (entry.frameLastUse !== -1) return entry;
            if (!idle || isOlder(idle, entry)) idle = entry;
        }
        return idle;
    }

    private _addPooled<T extends Resource> (store: ResourceStore<T>, key: string, resource: T, bytes: number): PoolEntry<T> {
        let bucket = store.buckets.get(key);
        if (!bucket) store.buckets.set(key, bucket = []);
        const entry: PoolEntry<T> = {
            key, resource, bytes, idleCount: store.idleCount, names: new Set(), frameLastUse: -1, lastSerial: 0, lastAccess: 0,
            evict: (): void => {
                this._takeIdle(entry);
                const entries = store.buckets.get(key)!;
                entries.splice(entries.indexOf(entry), 1);
                if (!entries.length) store.buckets.delete(key);
                for (const name of entry.names) {
                    store.lastAssigned.delete(name);
                    if (store.frame.get(name)?.resource === resource) store.frame.delete(name);
                }
                store.notifyEviction(resource);
                resource.destroy();
            },
        };
        bucket.push(entry);
        return entry;
    }

    private _lease<T extends Resource> (
        store: ResourceStore<T>, name: string, entry: PoolEntry<T>, prev: PoolEntry<T> | undefined, lastUse: number,
        logicalByteSize?: number,
    ): T {
        if (entry.frameLastUse === -1) {
            this._takeIdle(entry);
            this._leased.push(entry);
        }
        entry.frameLastUse = lastUse;
        entry.lastSerial = this._serial;
        entry.lastAccess = ++this._access;
        if (prev !== entry) {
            prev?.names.delete(name);
            entry.names.add(name);
            store.lastAssigned.set(name, entry);
        }
        store.frame.set(name, { resource: entry.resource, logicalByteSize });
        return entry.resource;
    }

    private _takeIdle (entry: PoolEntry<Resource>): void {
        if (this._idle.delete(entry)) {
            --this.stats[entry.idleCount];
            this.stats.estimatedIdleBytes -= entry.bytes;
        }
    }

    private _getView (texture: GPUTexture, options: WebGPUTextureViewOptions | undefined, role: WebGPUTextureViewRole | undefined): GPUTextureView {
        const attachment = role === 'color-attachment' || role === 'resolve-target' || role === 'depth-attachment';
        const dimension = options?.dimension ?? (attachment ? (texture.dimension === '3d' && role === 'color-attachment' ? '3d' : '2d') : undefined);
        const mipLevelCount = options?.mipLevelCount ?? (attachment || role === 'storage' ? 1 : undefined);
        const arrayLayerCount = options?.arrayLayerCount ?? (attachment ? 1 : undefined);
        const baseMipLevel = options?.baseMipLevel ?? 0;
        const baseArrayLayer = options?.baseArrayLayer ?? 0;
        const format = options?.format;
        let aspect = options?.aspect ?? 'all';
        if (options?.aspect === undefined && role === 'sampled') {
            if (isCombinedDepthStencil(texture.format)) aspect = options?.plane === 1 ? 'stencil-only' : 'depth-only';
            else if (texture.format === 'depth16unorm' || texture.format === 'depth24plus' || texture.format === 'depth32float') aspect = 'depth-only';
        }

        const uid = this._host.uidOf(texture);
        let cache = this._textureViews.get(uid);
        if (!cache) this._textureViews.set(uid, cache = { texture, views: [] });
        for (const entry of cache.views) {
            if (entry.format === format && entry.dimension === dimension && entry.aspect === aspect
                && entry.baseMipLevel === baseMipLevel && entry.mipLevelCount === mipLevelCount
                && entry.baseArrayLayer === baseArrayLayer && entry.arrayLayerCount === arrayLayerCount) {
                entry.lastUsedSerial = this._serial;
                return entry.view;
            }
        }
        const key = { format, dimension, aspect, baseMipLevel, mipLevelCount, baseArrayLayer, arrayLayerCount };
        const view = texture.createView(key);
        cache.views.push({ ...key, view, lastUsedSerial: this._serial });
        return view;
    }

    private _evictTexture (texture: GPUTexture): void {
        const uid = this._host.uidOf(texture);
        const cache = this._textureViews.get(uid);
        if (cache) {
            for (const { view } of cache.views) this.onViewEvict?.(view, this._host.uidOf(view));
            this._textureViews.delete(uid);
        }
        this.onTextureEvict?.(texture, uid);
    }
}
