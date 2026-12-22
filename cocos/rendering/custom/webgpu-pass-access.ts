import type { Buffer, InputAssembler, Texture } from '../../gfx';
import type { WebGPUBufferSlice } from '../webgpu/webgpu-pass-binding-table';
import type { WebGPUSceneBridge } from '../webgpu/webgpu-scene-bridge';
import type { ComputeView, ResourceGraph } from './render-graph';
import { ResourceGraphValue } from './render-graph';
import { AccessType, ResourceFlags } from './types';

export function isResourceView (graph: ResourceGraph, id: number): boolean {
    return graph.h(ResourceGraphValue.FormatView, id) || graph.h(ResourceGraphValue.SubresourceView, id);
}

export function resourceRoot (graph: ResourceGraph, id: number): number {
    while (id !== graph.N && isResourceView(graph, id)) id = graph.getParent(id);
    return id;
}

type TexRange = readonly [mipStart: number, mipEnd: number, layerStart: number, layerEnd: number, planes: number];
const FULL_TEX: TexRange = [0, Infinity, 0, Infinity, 3];

function gfxTexRange (tex: Texture | null | undefined): TexRange {
    if (!tex || !('viewInfo' in tex) || !tex.viewInfo) return FULL_TEX;
    const raw = tex as Texture & { isTextureView?: boolean; info?: unknown };
    if (!raw.isTextureView && raw.info) return FULL_TEX;
    const vi = tex.viewInfo;
    return [
        vi.baseLevel,
        vi.levelCount ? vi.baseLevel + vi.levelCount : Infinity,
        vi.baseLayer,
        vi.layerCount ? vi.baseLayer + vi.layerCount : Infinity,
        !vi.planeCount || vi.planeCount > 1 ? 3 : (vi.basePlane === 1 ? 2 : 1),
    ];
}

/** 图顶点使用非负编号，已存在的物理对象按 UID 使用负数编号。 */
export class WebGPUResourceKeys {
    private readonly _keys = new Map<number, number>();
    private readonly _buffers = new Map<Buffer, { slice: WebGPUBufferSlice; label: string }>();
    private readonly _texRanges = new Map<string, TexRange>();

    constructor (private readonly _graph: ResourceGraph, private readonly _bridge: WebGPUSceneBridge) {}

    public clear (): void {
        this._keys.clear();
        this._buffers.clear();
        this._texRanges.clear();
    }

    public physical (object: object): number {
        return -1 - this._bridge.uidOf(object);
    }

    public texture (source: Texture, label?: string): number | null {
        const native = this._bridge.unwrapTexture(source);
        if (!native) return null;
        if (label) {
            const range = gfxTexRange(source);
            if (range !== FULL_TEX) this._texRanges.set(label, range);
        }
        return this.physical(native);
    }

    /** 仅在同 Pass 命中同一根纹理键时按需判定子资源区间是否不相交（如 mip 0 采样 + mip 1 附件）。 */
    public texturesDisjoint (attachmentName: string, bindingSource: string): boolean {
        const a = this._textureRange(attachmentName, true);
        const b = this._textureRange(bindingSource, false);
        if (!a || !b) return false;
        return (a[4] & b[4]) === 0 || a[0] >= b[1] || b[0] >= a[1] || a[2] >= b[3] || b[2] >= a[3];
    }

    private _textureRange (source: string, singleMip: boolean): TexRange | null {
        const cached = this._texRanges.get(source);
        if (cached) return singleMip ? [cached[0], Math.min(cached[1], cached[0] + 1), cached[2], cached[3], cached[4]] : cached;
        const graph = this._graph;
        const leaf = graph.find(source);
        if (leaf === graph.N) return null;
        const root = resourceRoot(graph, leaf);
        const kind = graph.w(root);
        let r: TexRange = (kind === ResourceGraphValue.PersistentTexture || kind === ResourceGraphValue.ManagedTexture)
            ? gfxTexRange(graph.value(kind, root).texture) : FULL_TEX;
        const chain: number[] = [];
        for (let cur = leaf; cur !== root; cur = graph.getParent(cur)) chain.push(cur);
        for (let i = chain.length - 1; i >= 0; --i) {
            const id = chain[i];
            if (!graph.h(ResourceGraphValue.SubresourceView, id)) continue;
            const v = graph.value(ResourceGraphValue.SubresourceView, id);
            const ms = r[0] + v.indexOrFirstMipLevel;
            const ls = r[2] + v.firstArraySlice;
            r = [
                ms, v.numMipLevels ? Math.min(r[1], ms + v.numMipLevels) : r[1],
                ls, v.numArraySlices ? Math.min(r[3], ls + v.numArraySlices) : r[3],
                v.numPlanes === 1 ? (v.firstPlane === 1 ? 2 : 1) : r[4],
            ];
        }
        return singleMip ? [r[0], Math.min(r[1], r[0] + 1), r[2], r[3], r[4]] : r;
    }

    public inputAssembler (ia: InputAssembler, access: WebGPUPassAccess, includeIndirect = true): void {
        for (const vb of ia.vertexBuffers) {
            if (vb) access.read(this.buffer(vb, 'InputAssembler.vertexBuffer'), 'InputAssembler.vertexBuffer');
        }
        if (ia.indexBuffer) access.read(this.buffer(ia.indexBuffer, 'InputAssembler.indexBuffer'), 'InputAssembler.indexBuffer');
        if (includeIndirect && ia.indirectBuffer) {
            access.read(this.buffer(ia.indirectBuffer, 'InputAssembler.indirectBuffer'), 'InputAssembler.indirectBuffer');
        }
    }

    public buffer (source: Buffer, label: string): number {
        let entry = this._buffers.get(source);
        if (!entry) {
            const slice = this._bridge.unwrapBufferSlice(source);
            if (!slice) throw new Error(`Missing WebGPU buffer "${label}"`);
            entry = { slice, label };
            this._buffers.set(source, entry);
        }
        return this.physical(entry.slice.buffer);
    }

    public validateBuffers (): void {
        for (const [source, { slice, label }] of this._buffers) {
            const current = this._bridge.unwrapBufferSlice(source);
            if (current?.buffer !== slice.buffer || current.offset !== slice.offset || current.size !== slice.size) {
                throw new Error(`WebGPU buffer changed after scheduling: "${label}"`);
            }
        }
    }

    public named (name: string): number {
        const graph = this._graph;
        const id = resourceRoot(graph, graph.find(name));
        if (id === graph.N) throw new Error(`Unknown WebGPU resource "${name}"`);
        const cached = this._keys.get(id);
        if (cached !== undefined) return cached;
        const kind = graph.w(id);
        let object: object | null = null;
        if (kind === ResourceGraphValue.PersistentBuffer || kind === ResourceGraphValue.ManagedBuffer) {
            const { buffer } = graph.value(kind, id);
            if (buffer) {
                const key = this.buffer(buffer, name);
                this._keys.set(id, key);
                return key;
            }
        } else if (kind === ResourceGraphValue.PersistentTexture || kind === ResourceGraphValue.ManagedTexture) {
            object = this._bridge.unwrapTexture(graph.value(kind, id).texture);
        } else if (kind === ResourceGraphValue.Swapchain) {
            const { swapchain, renderWindow, isDepthStencil } = graph.value(kind, id);
            const fb = renderWindow?.framebuffer;
            if (swapchain) object = isDepthStencil ? this._bridge.unwrapTexture(swapchain.depthStencilTexture) : swapchain;
            else object = this._bridge.unwrapTexture(isDepthStencil ? fb?.depthStencilTexture : fb?.colorTextures[0]);
        } else if (kind === ResourceGraphValue.Framebuffer) {
            const fb = graph.value(kind, id);
            const depth = graph.getDesc(id).flags & ResourceFlags.DEPTH_STENCIL_ATTACHMENT;
            object = this._bridge.unwrapTexture(depth ? fb.depthStencilTexture : fb.colorTextures[0]);
        }
        const key = object ? this.physical(object) : id;
        this._keys.set(id, key);
        return key;
    }
}

/** 附件可以在组内连续写入，但不能同时用作 Shader 输入。 */
export class WebGPUPassAccess {
    private readonly _reads = new Map<number, string>();
    private readonly _writes = new Map<number, { source: string; slot: string }>();
    private _writeConflict = '';
    private readonly _attachments = new Map<number, string>();

    public clear (): void {
        this._reads.clear();
        this._writes.clear();
        this._writeConflict = '';
        this._attachments.clear();
    }

    public read (key: number, source: string): void { this._reads.set(key, source); }
    public attachment (key: number, name: string): void { this._attachments.set(key, name); }

    public write (key: number, source: string, slot = source): void {
        const prev = this._writes.get(key);
        if (!prev) this._writes.set(key, { source, slot });
        else if (prev.slot !== slot) this._writeConflict ||= `"${prev.source}" (${prev.slot}) and "${source}" (${slot}).`;
    }

    public addViews (keys: WebGPUResourceKeys, views: ReadonlyMap<string, readonly ComputeView[]>): void {
        for (const [name, bindings] of views) {
            const key = keys.named(name);
            for (const view of bindings) {
                if (view.accessType === AccessType.READ) this.read(key, name);
                else this.write(key, name, view.name || name);
            }
        }
    }

    public validate (pass: string, keys?: WebGPUResourceKeys): void {
        if (this._writeConflict) throw new Error(`WebGPU read-write hazard in "${pass}": ${this._writeConflict}`);
        for (const [key, { source: name }] of this._writes) {
            const read = this._reads.get(key);
            if (read !== undefined) throw new Error(`WebGPU read-write hazard in "${pass}": "${name}" and "${read}".`);
        }
        for (const [key, name] of this._attachments) {
            const binding = this._reads.get(key) ?? this._writes.get(key)?.source;
            if (binding !== undefined && !keys?.texturesDisjoint(name, binding)) {
                throw new Error(`WebGPU read-write hazard in "${pass}": "${name}" and "${binding}".`);
            }
        }
    }

    public conflicts (next: WebGPUPassAccess): boolean {
        for (const key of next._reads.keys()) {
            if (this._writes.has(key) || this._attachments.has(key)) return true;
        }
        for (const key of next._writes.keys()) {
            if (this._reads.has(key) || this._writes.has(key) || this._attachments.has(key)) return true;
        }
        for (const key of next._attachments.keys()) {
            if (this._reads.has(key) || this._writes.has(key)) return true;
        }
        return false;
    }

    public append (next: WebGPUPassAccess): void {
        for (const [key, source] of next._reads) this._reads.set(key, source);
        for (const [key, source] of next._writes) this._writes.set(key, source);
        for (const [key, source] of next._attachments) this._attachments.set(key, source);
    }
}
