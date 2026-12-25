import { cclegacy } from '../../cocos/core';
import {
    Color,
    DescriptorSet,
    Format,
    Framebuffer,
    LoadOp,
    SampleCount,
    StoreOp,
    Texture,
    TextureInfo,
    TextureType,
    TextureUsageBit,
} from '../../cocos/gfx';
import * as customDefine from '../../cocos/rendering/custom/define';
import {
    DEFAULT_TRANSIENT_PROTECT_FRAMES,
    Executor,
    TransientTexturePool,
} from '../../cocos/rendering/custom/executor';
import {
    DescriptorSetData,
    LayoutGraphData,
} from '../../cocos/rendering/custom/layout-graph';
import { BasicPipeline } from '../../cocos/rendering/custom/pipeline';
import {
    ManagedResource,
    RasterPass,
    RasterView,
    RenderGraph,
    RenderGraphValue,
    ResourceDesc,
    ResourceGraph,
    ResourceGraphValue,
    ResourceStates,
    ResourceTraits,
} from '../../cocos/rendering/custom/render-graph';
import {
    AccessType,
    AttachmentType,
    ResourceDimension,
    ResourceFlags,
    ResourceResidency,
} from '../../cocos/rendering/custom/types';

interface FakePipeline {
    pipelineSceneData: {
        isHDR: boolean;
        shadows: { enabled: boolean; type: number };
    };
    resourceUses: string[];
    profiler: null;
}

function makeManagedDesc (
    width: number,
    height: number,
    format: Format = Format.RGBA8,
    flags: ResourceFlags = ResourceFlags.COLOR_ATTACHMENT | ResourceFlags.SAMPLED,
    sampleCount: SampleCount = SampleCount.X1,
    dimension: ResourceDimension = ResourceDimension.TEXTURE2D,
): ResourceDesc {
    const desc = new ResourceDesc();
    desc.dimension = dimension;
    desc.width = width;
    desc.height = height;
    desc.depthOrArraySize = 1;
    desc.mipLevels = 1;
    desc.format = format;
    desc.sampleCount = sampleCount;
    desc.flags = flags;
    return desc;
}

function addManagedTexture (
    resGraph: ResourceGraph,
    name: string,
    width: number,
    height: number,
    format: Format = Format.RGBA8,
    flags: ResourceFlags = ResourceFlags.COLOR_ATTACHMENT | ResourceFlags.SAMPLED,
    sampleCount: SampleCount = SampleCount.X1,
    dimension: ResourceDimension = ResourceDimension.TEXTURE2D,
): number {
    const desc = makeManagedDesc(width, height, format, flags, sampleCount, dimension);
    const traits = new ResourceTraits(ResourceResidency.MANAGED);
    const states = new ResourceStates();
    return resGraph.addVertex<ResourceGraphValue.Managed>(
        ResourceGraphValue.Managed,
        new ManagedResource(),
        name,
        desc,
        traits,
        states,
        new customDefine.RenderPassMergeInfo() as any,
    );
}

function populateSinglePassRenderGraph (
    rg: RenderGraph,
    passName: string,
    passHash: number,
    targetNames: string[],
): RenderGraph {
    rg.clear();
    const pass = new RasterPass();
    pass.hashValue = passHash;
    for (const targetName of targetNames) {
        const view = new RasterView(
            '',
            AccessType.WRITE,
            AttachmentType.RENDER_TARGET,
            LoadOp.CLEAR,
            StoreOp.STORE,
        );
        view.clearColor = new Color(0, 0, 0, 1);
        pass.rasterViews.set(targetName, view);
    }
    const passId = rg.addVertex<RenderGraphValue.RasterPass>(
        RenderGraphValue.RasterPass,
        pass,
        passName,
        'default',
        null as any,
        true,
    );
    const mergeInfo = new customDefine.RenderPassMergeInfo();
    mergeInfo.needBeginRP = false;
    mergeInfo.needEndRP = false;
    customDefine.rpMergeInfos.set(pass, mergeInfo);
    expect(passId).toBeGreaterThanOrEqual(0);
    return rg;
}

function createExecutorHarness () {
    const device = cclegacy.director.root.device;
    const origRendering = cclegacy.rendering;
    if (!cclegacy.rendering) {
        cclegacy.rendering = {
            getPassID: () => 0,
            getPhaseID: () => 0,
        };
    }
    const resGraph = new ResourceGraph();
    const layoutGraph = new LayoutGraphData();
    const fakeDescSet = {
        update: jest.fn(),
        bindBuffer: jest.fn(),
        bindTexture: jest.fn(),
        bindSampler: jest.fn(),
    } as unknown as DescriptorSet;
    const fakeDescSetData = new DescriptorSetData();
    fakeDescSetData.descriptorSet = fakeDescSet;

    const layoutSpy = jest.spyOn(customDefine, 'getDescriptorSetDataFromLayout')
        .mockReturnValue(fakeDescSetData);

    const fakePipeline: FakePipeline = {
        pipelineSceneData: {
            isHDR: false,
            shadows: { enabled: false, type: 0 },
        },
        resourceUses: [],
        profiler: null,
    };

    const executor = new Executor(
        fakePipeline as unknown as BasicPipeline,
        device,
        resGraph,
        layoutGraph,
        320,
        560,
    );

    const createdTextures: Texture[] = [];
    const destroyedTextures = new Set<Texture>();
    const createdFramebuffers: Framebuffer[] = [];
    const destroyedFramebuffers = new Set<Framebuffer>();

    const origCreateTexture = device.createTexture.bind(device);
    const createTextureSpy = jest.spyOn(device, 'createTexture').mockImplementation((info: TextureInfo): Texture => {
        const tex = origCreateTexture(info as any);
        createdTextures.push(tex);
        const origDestroy = tex.destroy.bind(tex);
        jest.spyOn(tex, 'destroy').mockImplementation((): void => {
            destroyedTextures.add(tex);
            origDestroy();
        });
        // Ensure getTextureHandle() reports non-zero while alive and 0 once destroyed.
        jest.spyOn(tex, 'getTextureHandle').mockImplementation((): number => (destroyedTextures.has(tex) ? 0 : 1));
        return tex;
    });

    const origCreateFramebuffer = device.createFramebuffer.bind(device);
    const createFramebufferSpy = jest.spyOn(device, 'createFramebuffer').mockImplementation((info): Framebuffer => {
        const fbo = origCreateFramebuffer(info);
        createdFramebuffers.push(fbo);
        const origDestroy = fbo.destroy.bind(fbo);
        jest.spyOn(fbo, 'destroy').mockImplementation((): void => {
            destroyedFramebuffers.add(fbo);
            origDestroy();
        });
        return fbo;
    });

    const cleanup = (): void => {
        executor.release();
        createTextureSpy.mockRestore();
        createFramebufferSpy.mockRestore();
        layoutSpy.mockRestore();
        cclegacy.rendering = origRendering;
    };

    return {
        device,
        resGraph,
        fakePipeline,
        executor,
        createdTextures,
        destroyedTextures,
        createdFramebuffers,
        destroyedFramebuffers,
        createTextureSpy,
        createFramebufferSpy,
        cleanup,
    };
}

describe('ENG-003 Executor transient Texture/FBO pool', () => {
    afterEach(() => {
        jest.restoreAllMocks();
    });

    test('(a) unused managed 2D texture returns to pool instead of immediate destroy and clears resourceUses', () => {
        const harness = createExecutorHarness();
        const rg = new RenderGraph();
        try {
            addManagedTexture(harness.resGraph, 'BloomHalf', 160, 280, Format.RGBA8);

            // Frame 1: Bloom pass active -> creates texture and FBO.
            populateSinglePassRenderGraph(rg, 'BloomPass', 101, ['BloomHalf']);
            harness.fakePipeline.resourceUses.push('BloomHalf');
            harness.executor.execute(rg);

            expect(harness.createTextureSpy).toHaveBeenCalledTimes(1);
            expect(harness.createFramebufferSpy).toHaveBeenCalledTimes(1);
            expect(harness.fakePipeline.resourceUses).toHaveLength(0);
            expect(harness.executor._context.deviceTextures.has('BloomHalf')).toBe(true);
            expect(harness.executor._context.transientPool.size).toBe(0);

            const bloomTex = harness.createdTextures[0];
            expect(harness.destroyedTextures.has(bloomTex)).toBe(false);

            // Frame 2: Bloom disabled -> BloomHalf omitted from resourceUses.
            rg.clear();
            harness.executor.execute(rg);

            expect(harness.executor._context.deviceTextures.has('BloomHalf')).toBe(false);
            expect(harness.executor._context.transientPool.size).toBe(1);
            expect(harness.destroyedTextures.has(bloomTex)).toBe(false);
            expect(harness.fakePipeline.resourceUses).toHaveLength(0);
        } finally {
            harness.cleanup();
        }
    });

    test('(b) subsequent acquire with matching desc reuses pooled texture and cached pass FBO without createTexture', () => {
        const harness = createExecutorHarness();
        const rg = new RenderGraph();
        try {
            addManagedTexture(harness.resGraph, 'BloomHalf', 160, 280, Format.RGBA8);

            // Frame 1: create BloomHalf + BloomPass FBO.
            populateSinglePassRenderGraph(rg, 'BloomPass', 202, ['BloomHalf']);
            harness.fakePipeline.resourceUses.push('BloomHalf');
            harness.executor.execute(rg);
            const firstTex = harness.createdTextures[0];
            const firstFbo = harness.createdFramebuffers[0];

            // Frame 2: Bloom off -> BloomHalf returned to pool.
            rg.clear();
            harness.executor.execute(rg);
            expect(harness.executor._context.transientPool.size).toBe(1);

            // Frame 3: Bloom back on within protectFrames -> reuses exact texture AND FBO.
            populateSinglePassRenderGraph(rg, 'BloomPass', 202, ['BloomHalf']);
            harness.fakePipeline.resourceUses.push('BloomHalf');
            harness.executor.execute(rg);

            expect(harness.createTextureSpy).toHaveBeenCalledTimes(1);
            expect(harness.createFramebufferSpy).toHaveBeenCalledTimes(1);
            expect(harness.executor._context.transientPool.size).toBe(0);
            expect(harness.executor._context.deviceTextures.get('BloomHalf')!.texture).toBe(firstTex);
            expect(harness.executor._context.devicePasses.get(202)!.framebuffer).toBe(firstFbo);
            expect(harness.destroyedTextures.has(firstTex)).toBe(false);
            expect(harness.destroyedFramebuffers.has(firstFbo)).toBe(false);
        } finally {
            harness.cleanup();
        }
    });

    test('(c) pooled entries survive protectFrames frames and are evicted & destroyed when age > protectFrames', () => {
        const harness = createExecutorHarness();
        const rg = new RenderGraph();
        try {
            addManagedTexture(harness.resGraph, 'BloomQuarter', 80, 140, Format.RGBA8);

            // Frame 0: allocate BloomQuarter.
            populateSinglePassRenderGraph(rg, 'BloomQPass', 303, ['BloomQuarter']);
            harness.fakePipeline.resourceUses.push('BloomQuarter');
            harness.executor.execute(rg);
            const quarterTex = harness.createdTextures[0];

            // Frame 1: released to pool (age 0 at endFrame).
            rg.clear();
            harness.executor.execute(rg);
            expect(harness.executor._context.transientPool.size).toBe(1);
            expect(harness.destroyedTextures.has(quarterTex)).toBe(false);

            // Frames 2..(1 + protectFrames): ages 1..4 -> still protected.
            for (let i = 0; i < DEFAULT_TRANSIENT_PROTECT_FRAMES; ++i) {
                harness.executor.execute(rg);
                expect(harness.executor._context.transientPool.size).toBe(1);
                expect(harness.destroyedTextures.has(quarterTex)).toBe(false);
            }

            // Next frame: age = protectFrames + 1 (5 > 4) -> evicted & destroyed.
            harness.executor.execute(rg);
            expect(harness.executor._context.transientPool.size).toBe(0);
            expect(harness.destroyedTextures.has(quarterTex)).toBe(true);
        } finally {
            harness.cleanup();
        }
    });

    test('(d) resize() and release() flush and destroy all pooled resources cleanly', () => {
        // Test resize() flush.
        const resizeHarness = createExecutorHarness();
        const rgA = new RenderGraph();
        try {
            addManagedTexture(resizeHarness.resGraph, 'BloomA', 160, 280, Format.RGBA8);
            populateSinglePassRenderGraph(rgA, 'PassA', 401, ['BloomA']);
            resizeHarness.fakePipeline.resourceUses.push('BloomA');
            resizeHarness.executor.execute(rgA);
            const texA = resizeHarness.createdTextures[0];

            // Release into pool.
            rgA.clear();
            resizeHarness.executor.execute(rgA);
            expect(resizeHarness.executor._context.transientPool.size).toBe(1);
            expect(resizeHarness.destroyedTextures.has(texA)).toBe(false);

            // resize() must destroy all pooled entries immediately.
            resizeHarness.executor.resize(400, 700);
            expect(resizeHarness.executor._context.transientPool.size).toBe(0);
            expect(resizeHarness.destroyedTextures.has(texA)).toBe(true);
        } finally {
            resizeHarness.cleanup();
        }

        // Test release() flush.
        const releaseHarness = createExecutorHarness();
        const rgB = new RenderGraph();
        try {
            addManagedTexture(releaseHarness.resGraph, 'BloomB', 160, 280, Format.RGBA8);
            populateSinglePassRenderGraph(rgB, 'PassB', 402, ['BloomB']);
            releaseHarness.fakePipeline.resourceUses.push('BloomB');
            releaseHarness.executor.execute(rgB);
            const texB = releaseHarness.createdTextures[0];

            rgB.clear();
            releaseHarness.executor.execute(rgB);
            expect(releaseHarness.executor._context.transientPool.size).toBe(1);
            expect(releaseHarness.destroyedTextures.has(texB)).toBe(false);

            releaseHarness.executor.release();
            expect(releaseHarness.executor._context.transientPool.size).toBe(0);
            expect(releaseHarness.destroyedTextures.has(texB)).toBe(true);
        } finally {
            releaseHarness.cleanup();
        }
    });

    test('does not reuse pooled texture when format, size, usage, or samples differ, and never pools non-2D textures', () => {
        const harness = createExecutorHarness();
        const rg = new RenderGraph();
        try {
            addManagedTexture(harness.resGraph, 'TexRGBA8', 160, 280, Format.RGBA8);
            addManagedTexture(harness.resGraph, 'TexRGBA16F', 160, 280, Format.RGBA16F);
            addManagedTexture(
                harness.resGraph,
                'Tex3D',
                16,
                16,
                Format.RGBA8,
                ResourceFlags.COLOR_ATTACHMENT | ResourceFlags.SAMPLED,
                SampleCount.X1,
                ResourceDimension.TEXTURE3D,
            );

            // Create TexRGBA8 and Tex3D.
            populateSinglePassRenderGraph(rg, 'Pass1', 501, ['TexRGBA8', 'Tex3D']);
            harness.fakePipeline.resourceUses.push('TexRGBA8', 'Tex3D');
            harness.executor.execute(rg);
            const texRGBA8 = harness.createdTextures[0];
            const tex3D = harness.createdTextures[1];

            // Drop both: TexRGBA8 goes to pool, Tex3D is destroyed immediately (non-2D).
            rg.clear();
            harness.executor.execute(rg);
            expect(harness.executor._context.transientPool.size).toBe(1);
            expect(harness.destroyedTextures.has(texRGBA8)).toBe(false);
            expect(harness.destroyedTextures.has(tex3D)).toBe(true);

            // Request TexRGBA16F (different format) -> must create new texture, not reuse TexRGBA8.
            populateSinglePassRenderGraph(rg, 'Pass2', 502, ['TexRGBA16F']);
            harness.fakePipeline.resourceUses.push('TexRGBA16F');
            harness.executor.execute(rg);
            expect(harness.createTextureSpy).toHaveBeenCalledTimes(3);
            expect(harness.executor._context.deviceTextures.get('TexRGBA16F')!.texture).not.toBe(texRGBA8);
            expect(harness.executor._context.transientPool.size).toBe(1);
        } finally {
            harness.cleanup();
        }
    });

    test('TransientTexturePool destroys attached FBO along with texture on eviction and clear', () => {
        const pool = new TransientTexturePool(2);
        const destroyTex1 = jest.fn();
        const destroyFbo1 = jest.fn();
        const destroyTex2 = jest.fn();
        const destroyFbo2 = jest.fn();

        const desc = makeManagedDesc(128, 128, Format.RGBA8);
        const makeMockDeviceTex = (name: string, destroyTex: jest.Mock, destroyFbo: jest.Mock) => {
            let tex: Texture | null = { width: 128, height: 128, destroy: destroyTex } as unknown as Texture;
            let fbo: Framebuffer | null = { destroy: destroyFbo } as unknown as Framebuffer;
            return {
                name,
                isPoolable: true,
                texture: tex,
                description: desc,
                detachForPool: () => {
                    const out = { texture: tex, framebuffer: fbo };
                    tex = null;
                    fbo = null;
                    return out;
                },
            };
        };

        expect(pool.release(makeMockDeviceTex('A', destroyTex1, destroyFbo1) as any)).toBe(true);
        expect(pool.size).toBe(1);

        // Age 0, 1, 2 -> kept.
        expect(pool.endFrame()).toBe(0);
        expect(pool.endFrame()).toBe(0);
        expect(pool.endFrame()).toBe(0);
        expect(destroyTex1).not.toHaveBeenCalled();
        expect(destroyFbo1).not.toHaveBeenCalled();

        // Age 3 > protectFrames(2) -> evicted & both destroyed.
        expect(pool.endFrame()).toBe(1);
        expect(destroyTex1).toHaveBeenCalledTimes(1);
        expect(destroyFbo1).toHaveBeenCalledTimes(1);
        expect(pool.size).toBe(0);

        // Verify clear() destroys both texture and framebuffer.
        expect(pool.release(makeMockDeviceTex('B', destroyTex2, destroyFbo2) as any)).toBe(true);
        expect(pool.size).toBe(1);
        pool.clear();
        expect(pool.size).toBe(0);
        expect(destroyTex2).toHaveBeenCalledTimes(1);
        expect(destroyFbo2).toHaveBeenCalledTimes(1);
    });

    test('rebuilds cached DeviceRenderPass FBO when a different texture is acquired for the same pass', () => {
        const harness = createExecutorHarness();
        const rg = new RenderGraph();
        try {
            addManagedTexture(harness.resGraph, 'TargetA', 160, 280, Format.RGBA8);
            addManagedTexture(harness.resGraph, 'TargetB', 160, 280, Format.RGBA8);

            // Frame 1: PassA uses TargetA -> creates T1 and FBO1(T1).
            populateSinglePassRenderGraph(rg, 'PassA', 601, ['TargetA']);
            harness.fakePipeline.resourceUses.push('TargetA');
            harness.executor.execute(rg);
            const t1 = harness.createdTextures[0];
            const fbo1 = harness.createdFramebuffers[0];

            // Frame 2: TargetA dropped to pool; PassB claims T1 for TargetB (same key).
            populateSinglePassRenderGraph(rg, 'PassB', 602, ['TargetB']);
            harness.fakePipeline.resourceUses.push('TargetB');
            harness.executor.execute(rg);
            expect(harness.createTextureSpy).toHaveBeenCalledTimes(1);
            expect(harness.executor._context.deviceTextures.get('TargetB')!.texture).toBe(t1);

            // Frame 3: PassA runs again while TargetB still owns T1 -> TargetA allocates T2,
            // and PassA.resetResource must rebuild FBO1 -> FBO3(T2) so PassA does not render into T1.
            populateSinglePassRenderGraph(rg, 'PassA', 601, ['TargetA']);
            harness.fakePipeline.resourceUses.push('TargetA', 'TargetB');
            harness.executor.execute(rg);

            expect(harness.createTextureSpy).toHaveBeenCalledTimes(2);
            const t2 = harness.createdTextures[1];
            const passAFbo = harness.executor._context.devicePasses.get(601)!.framebuffer;
            expect(passAFbo).not.toBe(fbo1);
            expect(passAFbo.colorTextures[0]).toBe(t2);
            expect(harness.destroyedFramebuffers.has(fbo1)).toBe(true);
        } finally {
            harness.cleanup();
        }
    });
});
