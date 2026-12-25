import { BufferTextureCopy, ClearFlagBit, Format, Framebuffer, Rect, RenderPass, RenderPassInfo, StoreOp } from '../../cocos/gfx';
import { WebGLConstants } from '../../cocos/gfx/gl-constants';
import { RenderPipeline } from '../../cocos/rendering/render-pipeline';
import {
    WebGL2CmdFuncCopyBuffersToTexture,
    WebGL2CmdFuncEndRenderPass,
} from '../../cocos/gfx/webgl2/webgl2-commands';
import * as commands from '../../cocos/gfx/webgl2/webgl2-commands';
import { WebGL2DeviceManager } from '../../cocos/gfx/webgl2/webgl2-define';
import { WebGL2Device } from '../../cocos/gfx/webgl2/webgl2-device';
import {
    IWebGL2GPUFramebuffer,
    IWebGL2GPURenderPass,
    IWebGL2GPUTexture,
} from '../../cocos/gfx/webgl2/webgl2-gpu-objects';
import { WebGL2PrimaryCommandBuffer } from '../../cocos/gfx/webgl2/webgl2-primary-command-buffer';

function makeDeviceMock (glOverrides: Record<string, unknown>, glFramebuffer: WebGLFramebuffer | null = null) {
    const cache = {
        texUnit: 0,
        glTexUnits: [{ glTexture: null as WebGLTexture | null }],
        glFramebuffer,
        scissorRect: new Rect(0, 0, 160, 280),
    };
    return {
        cache,
        device: {
            gl: glOverrides,
            getStateCache: () => cache,
        } as unknown as WebGL2Device,
    };
}

describe('WebGL2 ENG-001 dirty-rect UNPACK_ROW_LENGTH upload', () => {
    test('uses UNPACK_ROW_LENGTH and direct srcOffset with zero view allocation for strided RGBA8 sub-rect', () => {
        const calls: string[] = [];
        const pixelStorei = jest.fn((pname: number, param: number) => {
            calls.push(`pixelStorei:${pname}:${param}`);
        });
        const texSubImage2D = jest.fn((...args: unknown[]) => {
            calls.push(`texSubImage2D:${args.length}`);
        });
        const bindTexture = jest.fn();

        const { device } = makeDeviceMock({ pixelStorei, texSubImage2D, bindTexture });
        const glTexture = {} as WebGLTexture;
        const gpuTexture = {
            format: Format.RGBA8,
            glTarget: WebGLConstants.TEXTURE_2D,
            glFormat: WebGLConstants.RGBA,
            glInternalFmt: WebGLConstants.RGBA8,
            glType: WebGLConstants.UNSIGNED_BYTE,
            glTexture,
            width: 160,
            height: 280,
        } as unknown as IWebGL2GPUTexture;

        const src = new Uint8Array(160 * 280 * 4);
        const region = new BufferTextureCopy();
        region.buffOffset = (30 * 160 + 20) * 4;
        region.buffStride = 160;
        region.buffTexHeight = 280;
        region.texOffset.x = 20;
        region.texOffset.y = 30;
        region.texExtent.width = 48;
        region.texExtent.height = 64;

        WebGL2CmdFuncCopyBuffersToTexture(device, [src], gpuTexture, [region]);

        expect(calls).toEqual([
            `pixelStorei:${WebGLConstants.UNPACK_ROW_LENGTH}:160`,
            'texSubImage2D:10',
            `pixelStorei:${WebGLConstants.UNPACK_ROW_LENGTH}:0`,
        ]);
        expect(texSubImage2D).toHaveBeenCalledWith(
            WebGLConstants.TEXTURE_2D,
            0,
            20,
            30,
            48,
            64,
            WebGLConstants.RGBA,
            WebGLConstants.UNSIGNED_BYTE,
            src,
            region.buffOffset,
        );
        // Confirm exact same Uint8Array reference (no view allocation or CPU copy).
        expect(texSubImage2D.mock.calls[0][8]).toBe(src);
    });

    test('resets UNPACK_ROW_LENGTH to 0 even when texSubImage2D throws', () => {
        const pixelStorei = jest.fn();
        const texSubImage2D = jest.fn(() => {
            throw new Error('simulated driver error');
        });
        const { device } = makeDeviceMock({ pixelStorei, texSubImage2D, bindTexture: jest.fn() });
        const gpuTexture = {
            format: Format.RGBA8,
            glTarget: WebGLConstants.TEXTURE_2D,
            glFormat: WebGLConstants.RGBA,
            glInternalFmt: WebGLConstants.RGBA8,
            glType: WebGLConstants.UNSIGNED_BYTE,
            glTexture: {} as WebGLTexture,
            width: 160,
            height: 280,
        } as unknown as IWebGL2GPUTexture;

        const src = new Uint8Array(160 * 280 * 4);
        const region = new BufferTextureCopy();
        region.buffStride = 160;
        region.texExtent.width = 32;
        region.texExtent.height = 32;

        expect(() => WebGL2CmdFuncCopyBuffersToTexture(device, [src], gpuTexture, [region])).toThrow('simulated driver error');
        expect(pixelStorei).toHaveBeenNthCalledWith(1, WebGLConstants.UNPACK_ROW_LENGTH, 160);
        expect(pixelStorei).toHaveBeenLastCalledWith(WebGLConstants.UNPACK_ROW_LENGTH, 0);
    });

    test('does not touch UNPACK_ROW_LENGTH for compressed textures', () => {
        const pixelStorei = jest.fn();
        const compressedTexSubImage2D = jest.fn();
        const { device } = makeDeviceMock({
            pixelStorei,
            compressedTexSubImage2D,
            bindTexture: jest.fn(),
        });
        const gpuTexture = {
            format: Format.ETC2_RGBA8,
            glTarget: WebGLConstants.TEXTURE_2D,
            glFormat: WebGLConstants.COMPRESSED_RGBA8_ETC2_EAC,
            glInternalFmt: WebGLConstants.COMPRESSED_RGBA8_ETC2_EAC,
            glType: WebGLConstants.UNSIGNED_BYTE,
            glTexture: {} as WebGLTexture,
            width: 16,
            height: 16,
        } as unknown as IWebGL2GPUTexture;

        // 16x16 ETC2 RGBA8 = 4x4 blocks * 16 bytes = 256 bytes.
        const src = new Uint8Array(256);
        const region = new BufferTextureCopy();
        region.buffStride = 16;
        region.buffTexHeight = 16;
        region.texExtent.width = 8;
        region.texExtent.height = 8;

        WebGL2CmdFuncCopyBuffersToTexture(device, [src], gpuTexture, [region]);

        expect(pixelStorei).not.toHaveBeenCalled();
        expect(compressedTexSubImage2D).toHaveBeenCalledTimes(1);
    });

    test('resets reused extent.depth to 1 between TEXTURE_3D and strided TEXTURE_2D uploads (Codex P1 regression)', () => {
        const texSubImage3D = jest.fn();
        const compressedTexSubImage2D = jest.fn();
        const { device } = makeDeviceMock({
            pixelStorei: jest.fn(),
            texSubImage3D,
            compressedTexSubImage2D,
            bindTexture: jest.fn(),
        });

        const tex3d = {
            format: Format.RGBA8,
            glTarget: WebGLConstants.TEXTURE_3D,
            glFormat: WebGLConstants.RGBA,
            glInternalFmt: WebGLConstants.RGBA8,
            glType: WebGLConstants.UNSIGNED_BYTE,
            glTexture: {} as WebGLTexture,
            width: 4,
            height: 4,
            depth: 2,
        } as unknown as IWebGL2GPUTexture;
        const r3d = new BufferTextureCopy();
        r3d.texExtent.width = 4;
        r3d.texExtent.height = 4;
        r3d.texExtent.depth = 2;
        WebGL2CmdFuncCopyBuffersToTexture(device, [new Uint8Array(4 * 4 * 2 * 4)], tex3d, [r3d]);

        const tex2d = {
            format: Format.ETC2_RGBA8,
            glTarget: WebGLConstants.TEXTURE_2D,
            glFormat: WebGLConstants.COMPRESSED_RGBA8_ETC2_EAC,
            glInternalFmt: WebGLConstants.COMPRESSED_RGBA8_ETC2_EAC,
            glType: WebGLConstants.UNSIGNED_BYTE,
            glTexture: {} as WebGLTexture,
            width: 16,
            height: 16,
        } as unknown as IWebGL2GPUTexture;
        const r2d = new BufferTextureCopy();
        r2d.buffStride = 16;
        r2d.buffTexHeight = 16;
        r2d.texExtent.width = 8;
        r2d.texExtent.height = 8;
        expect(() => WebGL2CmdFuncCopyBuffersToTexture(device, [new Uint8Array(256)], tex2d, [r2d])).not.toThrow();
        expect(compressedTexSubImage2D).toHaveBeenCalledTimes(1);
    });

    test('routes unaligned multi-byte source buffers through staging without RangeError (Codex P1 regression)', () => {
        const pixelStorei = jest.fn();
        const texSubImage2D = jest.fn();
        const { device } = makeDeviceMock({
            pixelStorei,
            texSubImage2D,
            bindTexture: jest.fn(),
        });

        const gpuTexture = {
            format: Format.R16F,
            glTarget: WebGLConstants.TEXTURE_2D,
            glFormat: WebGLConstants.RED,
            glInternalFmt: WebGLConstants.R16F,
            glType: WebGLConstants.HALF_FLOAT,
            glTexture: {} as WebGLTexture,
            width: 4,
            height: 4,
        } as unknown as IWebGL2GPUTexture;

        const buffer = new Uint8Array(new ArrayBuffer(9), 1, 8);
        const region = new BufferTextureCopy();
        region.buffOffset = 0;
        region.buffStride = 2;
        region.texExtent.width = 1;
        region.texExtent.height = 2;

        expect(() => WebGL2CmdFuncCopyBuffersToTexture(device, [buffer], gpuTexture, [region])).not.toThrow();
        expect(pixelStorei).not.toHaveBeenCalled();
        expect(texSubImage2D).toHaveBeenCalledTimes(1);
    });
});

describe('WebGL2 ENG-002 endRenderPass StoreOp.DISCARD invalidation', () => {
    afterEach(() => { jest.restoreAllMocks(); });

    test('invalidates discarded color, depth, and stencil attachments on offscreen FBO', () => {
        const invalidateFramebuffer = jest.fn();
        const bindFramebuffer = jest.fn();
        const fboHandle = {} as WebGLFramebuffer;
        const { device } = makeDeviceMock({ invalidateFramebuffer, bindFramebuffer }, null);

        const gpuPass = {
            colorAttachments: [
                { format: Format.RGBA8, storeOp: StoreOp.DISCARD },
                { format: Format.RGBA8, storeOp: StoreOp.STORE },
            ],
            depthStencilAttachment: {
                format: Format.DEPTH_STENCIL,
                depthStoreOp: StoreOp.DISCARD,
                stencilStoreOp: StoreOp.DISCARD,
            },
        } as unknown as IWebGL2GPURenderPass;
        const gpuFBO = {
            glFramebuffer: fboHandle,
            gpuColorViews: [{}, {}],
        } as unknown as IWebGL2GPUFramebuffer;

        WebGL2CmdFuncEndRenderPass(device, gpuPass, gpuFBO);

        expect(bindFramebuffer).toHaveBeenCalledWith(WebGLConstants.FRAMEBUFFER, fboHandle);
        expect(invalidateFramebuffer).toHaveBeenCalledWith(
            WebGLConstants.FRAMEBUFFER,
            [
                WebGLConstants.COLOR_ATTACHMENT0,
                WebGLConstants.DEPTH_ATTACHMENT,
                WebGLConstants.STENCIL_ATTACHMENT,
            ],
        );
    });

    test('skips invalidation when all attachments use StoreOp.STORE or on default backbuffer', () => {
        const invalidateFramebuffer = jest.fn();
        const { device } = makeDeviceMock({ invalidateFramebuffer, bindFramebuffer: jest.fn() }, {} as WebGLFramebuffer);

        const storePass = {
            colorAttachments: [{ format: Format.RGBA8, storeOp: StoreOp.STORE }],
            depthStencilAttachment: {
                format: Format.DEPTH_STENCIL,
                depthStoreOp: StoreOp.STORE,
                stencilStoreOp: StoreOp.STORE,
            },
        } as unknown as IWebGL2GPURenderPass;
        const offscreenFBO = {
            glFramebuffer: {} as WebGLFramebuffer,
            gpuColorViews: [{}],
        } as unknown as IWebGL2GPUFramebuffer;

        WebGL2CmdFuncEndRenderPass(device, storePass, offscreenFBO);
        expect(invalidateFramebuffer).not.toHaveBeenCalled();

        const discardPass = {
            colorAttachments: [{ format: Format.RGBA8, storeOp: StoreOp.DISCARD }],
            depthStencilAttachment: null,
        } as unknown as IWebGL2GPURenderPass;
        const defaultFBO = {
            glFramebuffer: null,
            gpuColorViews: [{}],
        } as unknown as IWebGL2GPUFramebuffer;

        WebGL2CmdFuncEndRenderPass(device, discardPass, defaultFBO);
        expect(invalidateFramebuffer).not.toHaveBeenCalled();
    });

    test('runs MSAA resolve strictly before StoreOp.DISCARD invalidation', () => {
        const order: string[] = [];
        const fboHandle = {} as WebGLFramebuffer;
        const { device } = makeDeviceMock({
            scissor: jest.fn(),
            bindFramebuffer: jest.fn(),
            invalidateFramebuffer: jest.fn(() => { order.push('invalidate'); }),
        }, fboHandle);

        jest.spyOn(WebGL2DeviceManager, 'instance', 'get').mockReturnValue(device);
        jest.spyOn(commands, 'WebGL2CmdFuncBeginRenderPass').mockImplementation(() => {});
        jest.spyOn(commands, 'WebGL2CmdFuncBlitTexture').mockImplementation(() => {
            order.push('resolve');
        });

        const framebuffer = {
            getGpuFramebuffer: () => ({
                glFramebuffer: fboHandle,
                width: 160,
                height: 280,
                gpuColorViews: [{ gpuTexture: { resolveTex: {} } }],
            }),
        } as unknown as Framebuffer;
        const pass = {
            getGpuRenderPass: () => ({
                colorAttachments: [{ format: Format.RGBA8, storeOp: StoreOp.DISCARD }],
                depthStencilAttachment: null,
            }),
        } as unknown as RenderPass;

        const cmd = new WebGL2PrimaryCommandBuffer();
        cmd.beginRenderPass(pass, framebuffer, new Rect(0, 0, 160, 280), [], 1, 0);
        cmd.endRenderPass();

        expect(order).toEqual(['resolve', 'invalidate']);
    });

    test('RenderPipeline.createRenderPass defaults depth/stencil storeOp to STORE and accepts explicit DISCARD (Codex P1 regression)', () => {
        const created: RenderPassInfo[] = [];
        const fakePipeline = Object.create(RenderPipeline.prototype) as RenderPipeline;
        (fakePipeline as unknown as { _device: unknown })._device = {
            getGeneralBarrier: () => ({}),
            createRenderPass: (info: RenderPassInfo) => {
                created.push(info);
                return {} as RenderPass;
            },
        };

        fakePipeline.createRenderPass(ClearFlagBit.ALL, Format.RGBA8, Format.DEPTH_STENCIL);
        fakePipeline.createRenderPass(ClearFlagBit.ALL, Format.RGBA8, Format.DEPTH_STENCIL, StoreOp.DISCARD);

        expect(created[0].depthStencilAttachment.depthStoreOp).toBe(StoreOp.STORE);
        expect(created[0].depthStencilAttachment.stencilStoreOp).toBe(StoreOp.STORE);
        expect(created[1].depthStencilAttachment.depthStoreOp).toBe(StoreOp.DISCARD);
        expect(created[1].depthStencilAttachment.stencilStoreOp).toBe(StoreOp.DISCARD);
    });
});
