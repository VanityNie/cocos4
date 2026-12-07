import { Quat, Vec3 } from '../../core';
import { Frustum } from '../../core/geometry';
import { RenderScene } from '../../render-scene';
import { Camera, DirectionalLight, LightType, Model, ShadowType, SpotLight } from '../../render-scene/scene';
import { PipelineSceneData } from '../pipeline-scene-data';
import { LayoutGraphData } from './layout-graph';
import { RenderGraph, RenderGraphValue, SceneData } from './render-graph';
import { SceneCulling } from './scene-culling';
import { SceneFlags } from './types';
import { DrawInstance, RenderQueue, RenderQueueQuery } from './web-pipeline-types';

function sameFrustum (frustum: Readonly<Frustum>, snapshot: Readonly<Frustum>): boolean {
    return frustum.planes.length === snapshot.planes.length
        && frustum.planes.every((plane, i) => plane.d === snapshot.planes[i].d && Vec3.strictEquals(plane.n, snapshot.planes[i].n));
}

function captureCamera (camera: Camera) {
    const node = camera.node;
    return {
        camera,
        node,
        matViewProj: camera.matViewProj.clone(),
        position: camera.position.clone(),
        forward: camera.forward.clone(),
        visibility: camera.visibility,
        clearFlag: camera.clearFlag,
        frustum: Frustum.clone(camera.frustum),
        aspect: camera.aspect,
        fov: camera.fov,
        worldPosition: node?.worldPosition.clone(),
        worldRotation: node?.worldRotation.clone(),
    };
}

function sameCamera (camera: Camera | null, snapshot: ReturnType<typeof captureCamera> | null): boolean {
    if (!camera || !snapshot) return camera === null && snapshot === null;
    const node = camera.node;
    return camera === snapshot.camera && node === snapshot.node
        && camera.matViewProj.strictEquals(snapshot.matViewProj)
        && camera.position.strictEquals(snapshot.position)
        && camera.forward.strictEquals(snapshot.forward)
        && camera.visibility === snapshot.visibility
        && camera.clearFlag === snapshot.clearFlag
        && sameFrustum(camera.frustum, snapshot.frustum)
        && camera.aspect === snapshot.aspect
        && camera.fov === snapshot.fov
        && (!node || (Vec3.strictEquals(node.worldPosition, snapshot.worldPosition!)
            && Quat.strictEquals(node.worldRotation, snapshot.worldRotation!)));
}

function captureLight (light: DirectionalLight) {
    return {
        light,
        node: light.node,
        direction: light.direction.clone(),
        shadowOrthoSize: light.shadowOrthoSize,
        shadowNear: light.shadowNear,
        shadowFar: light.shadowFar,
        csmLevel: light.csmLevel,
        shadowEnabled: light.shadowEnabled,
        shadowFixedArea: light.shadowFixedArea,
        shadowDistance: light.shadowDistance,
        shadowInvisibleOcclusionRange: light.shadowInvisibleOcclusionRange,
        csmLayerLambda: light.csmLayerLambda,
        csmOptimizationMode: light.csmOptimizationMode,
        worldPosition: light.node?.worldPosition.clone(),
        worldRotation: light.node?.worldRotation.clone(),
        rotation: light.node?.rotation.clone(),
    };
}

function sameLight (light: DirectionalLight | null, snapshot: ReturnType<typeof captureLight> | null): boolean {
    if (!light || !snapshot) return light === null && snapshot === null;
    const node = light.node;
    return light === snapshot.light && node === snapshot.node && node?.hasChangedFlags === 0
        && light.direction.strictEquals(snapshot.direction)
        && light.shadowOrthoSize === snapshot.shadowOrthoSize
        && light.shadowNear === snapshot.shadowNear
        && light.shadowFar === snapshot.shadowFar
        && light.csmLevel === snapshot.csmLevel
        && light.shadowEnabled === snapshot.shadowEnabled
        && light.shadowFixedArea === snapshot.shadowFixedArea
        && light.shadowDistance === snapshot.shadowDistance
        && light.shadowInvisibleOcclusionRange === snapshot.shadowInvisibleOcclusionRange
        && light.csmLayerLambda === snapshot.csmLayerLambda
        && light.csmOptimizationMode === snapshot.csmOptimizationMode
        && Vec3.strictEquals(node.worldPosition, snapshot.worldPosition!)
        && Quat.strictEquals(node.worldRotation, snapshot.worldRotation!)
        && Quat.strictEquals(node.rotation, snapshot.rotation!);
}

function captureModel (model: Model) {
    const { node, worldBounds } = model;
    return {
        model,
        enabled: model.enabled,
        visFlags: model.visFlags,
        castShadow: model.castShadow,
        priority: model.priority,
        node,
        layer: node?.layer,
        bounds: worldBounds?.clone(),
        position: worldBounds ? undefined : node?.worldPosition.clone(),
        subModels: model.subModels.map((subModel) => ({
            subModel,
            priority: subModel.priority,
            passes: subModel.passes.map((pass, i) => ({
                phaseID: pass.phaseID,
                blend: pass.blendState.targets[0].blend,
                batchingScheme: pass.batchingScheme,
                priority: pass.priority,
                shaderID: subModel.shaders[i]?.typedID,
            })),
        })),
    };
}

function sameModel (model: Model, snapshot: ReturnType<typeof captureModel>): boolean {
    const { node, worldBounds, subModels } = model;
    const { bounds, position } = snapshot;
    if (model !== snapshot.model || model.enabled !== snapshot.enabled || model.visFlags !== snapshot.visFlags
        || model.castShadow !== snapshot.castShadow || model.priority !== snapshot.priority || node !== snapshot.node
        || node?.layer !== snapshot.layer || subModels.length !== snapshot.subModels.length) return false;
    if (worldBounds) {
        if (!bounds || !worldBounds.center.strictEquals(bounds.center) || !worldBounds.halfExtents.strictEquals(bounds.halfExtents)) return false;
    } else if (bounds || (node && !Vec3.strictEquals(node.worldPosition, position!))) {
        return false;
    }
    for (let i = 0; i < subModels.length; ++i) {
        const subModel = subModels[i];
        const saved = snapshot.subModels[i];
        const passes = subModel.passes;
        if (subModel !== saved.subModel || subModel.priority !== saved.priority || passes.length !== saved.passes.length) return false;
        for (let j = 0; j < passes.length; ++j) {
            const pass = passes[j];
            const savedPass = saved.passes[j];
            if (pass.phaseID !== savedPass.phaseID || pass.blendState.targets[0].blend !== savedPass.blend
                || pass.batchingScheme !== savedPass.batchingScheme || pass.priority !== savedPass.priority
                || subModel.shaders[j]?.typedID !== savedPass.shaderID) return false;
        }
    }
    return true;
}

function captureModels (scene: RenderScene, previous?: ModelSnapshot): ModelSnapshot {
    const models = scene.models;
    const updateStamps = previous && previous.updateStamps.length >= models.length ? previous.updateStamps : new Float64Array(models.length);
    return {
        updateStamps,
        models: models.map((model, i) => {
            updateStamps[i] = model.updateStamp;
            return captureModel(model);
        }),
    };
}

function captureScene (data: SceneData, phaseID: number) {
    const { scene, camera, flags, light, cullingFlags, shadingLight } = data;
    const mainLight = flags & SceneFlags.SHADOW_CASTER ? scene?.mainLight : null;
    const directional = light.light?.type === LightType.DIRECTIONAL ? light.light as DirectionalLight : null;
    const csmLight = directional ? camera?.scene?.mainLight : null;
    const spot = light.light?.type === LightType.SPOT ? light.light as SpotLight : null;
    return {
        scene,
        camera: camera ? captureCamera(camera) : null,
        flags,
        cullingFlags,
        shadingLight,
        light: light.light,
        lightType: light.light?.type,
        level: light.level,
        phaseID,
        mainLight: mainLight ? captureLight(mainLight) : null,
        directional: directional ? captureLight(directional) : null,
        csmLight: csmLight ? captureLight(csmLight) : null,
        spotFrustum: spot ? Frustum.clone(spot.frustum) : null,
        lodCulled: scene?.lodGroups.length && camera ? scene.models.map((model) => scene.isCulledByLod(camera, model)) : [],
    };
}

function sameScene (data: SceneData, phaseID: number, snapshot: ReturnType<typeof captureScene>): boolean {
    const { scene, camera, flags, light, cullingFlags, shadingLight } = data;
    if (scene !== snapshot.scene || flags !== snapshot.flags || cullingFlags !== snapshot.cullingFlags || shadingLight !== snapshot.shadingLight
        || light.light !== snapshot.light || light.light?.type !== snapshot.lightType || light.level !== snapshot.level || phaseID !== snapshot.phaseID
        || !sameCamera(camera, snapshot.camera)) return false;
    const mainLight = flags & SceneFlags.SHADOW_CASTER ? scene?.mainLight : null;
    const directional = light.light?.type === LightType.DIRECTIONAL ? light.light as DirectionalLight : null;
    const csmLight = directional ? camera?.scene?.mainLight : null;
    if (!sameLight(mainLight ?? null, snapshot.mainLight) || !sameLight(directional, snapshot.directional)
        || !sameLight(csmLight ?? null, snapshot.csmLight)
        || (csmLight !== null && csmLight !== undefined && csmLight.csmLevel > 1 && csmLight.csmNeedUpdate)) return false;
    if (light.light?.type === LightType.SPOT && !sameFrustum((light.light as SpotLight).frustum, snapshot.spotFrustum!)) return false;

    const lodModelCount = scene?.lodGroups.length && camera ? scene.models.length : 0;
    if (lodModelCount !== snapshot.lodCulled.length) return false;
    for (let i = 0; i < lodModelCount; ++i) {
        if (scene!.isCulledByLod(camera!, scene!.models[i]) !== snapshot.lodCulled[i]) return false;
    }
    return true;
}

function captureShadows (pplSceneData: PipelineSceneData, useCsm: boolean) {
    const { shadows, csmLayers } = pplSceneData;
    return {
        enabled: shadows.enabled,
        type: shadows.type,
        planar: shadows.type === ShadowType.Planar ? shadows.matLight.clone() : null,
        csm: useCsm && shadows.type !== ShadowType.Planar ? {
            supported: pplSceneData.csmSupported,
            size: shadows.size.x,
            special: Frustum.copy(new Frustum(), csmLayers.specialLayer.validFrustum),
            layers: csmLayers.layers.map((layer) => ({
                near: layer.splitCameraNear,
                far: layer.splitCameraFar,
                frustum: Frustum.copy(new Frustum(), layer.validFrustum),
            })),
        } : null,
    };
}

function sameShadows (pplSceneData: PipelineSceneData, snapshot: ReturnType<typeof captureShadows>): boolean {
    const { shadows, csmLayers } = pplSceneData;
    if (shadows.enabled !== snapshot.enabled || shadows.type !== snapshot.type
        || (snapshot.planar && !shadows.matLight.strictEquals(snapshot.planar))) return false;
    const { csm } = snapshot;
    return !csm || (pplSceneData.csmSupported === csm.supported && shadows.size.x === csm.size
        && sameFrustum(csmLayers.specialLayer.validFrustum, csm.special) && csmLayers.layers.length === csm.layers.length
        && csmLayers.layers.every((layer, i) => layer.splitCameraNear === csm.layers[i].near
            && layer.splitCameraFar === csm.layers[i].far && sameFrustum(layer.validFrustum, csm.layers[i].frustum)));
}

interface ModelSnapshot {
    models: ReturnType<typeof captureModel>[];
    updateStamps: Float64Array;
}

interface FrameSnapshot {
    enableLightCulling: boolean;
    shadows: ReturnType<typeof captureShadows>;
    skyboxEnabled: boolean;
    skyboxModel: ReturnType<typeof captureModel> | null;
    scenes: ReturnType<typeof captureScene>[];
    models: Map<RenderScene, ModelSnapshot>;
    cachedQueries: (RenderQueueQuery | undefined)[];
}

export class WebGPUSceneCulling extends SceneCulling {
    private readonly _queueVersions = new WeakMap<RenderQueue, number>();
    private readonly _sceneVertices: number[] = [];
    private _snapshot: FrameSnapshot | null = null;

    public getQueueVersion (queue: RenderQueue): number {
        return this._queueVersions.get(queue) ?? 0;
    }

    public prepareFrame (rg: RenderGraph, lg: LayoutGraphData, pplSceneData: PipelineSceneData): boolean {
        const vertices = this._sceneVertices;
        vertices.length = 0;
        const options = globalThis as { __COCOS_WEBGPU_DISABLE_CULLING_CACHE__?: boolean };
        let eligible = options.__COCOS_WEBGPU_DISABLE_CULLING_CACHE__ !== true;
        let hasCameraScene = false;
        for (const v of rg.v()) {
            if (!rg.h(RenderGraphValue.Scene, v) || !rg.getValid(v)) continue;
            vertices.push(v);
            const data = rg.value(RenderGraphValue.Scene, v);
            if ((data.flags & (SceneFlags.REFLECTION_PROBE | SceneFlags.BLEND)) || data.light.probe !== null) {
                eligible = false;
            }
            if (data.scene && data.camera) hasCameraScene = true;
        }
        eligible = eligible && hasCameraScene;

        const previous = this._snapshot;
        if (eligible && previous && this.canReuse(rg, pplSceneData, previous)) {
            this.renderGraph = rg;
            this.layoutGraph = lg;
            this.renderQueueQueryIndex.clear();
            for (let i = 0; i < vertices.length; ++i) {
                const query = previous.cachedQueries[i];
                if (query) this.renderQueueQueryIndex.set(vertices[i], query);
            }
            return true;
        }

        this._snapshot = null;
        super.clear();
        super.buildRenderQueues(rg, lg, pplSceneData);
        for (const queue of this.renderQueues) {
            const nextVer = this.getQueueVersion(queue) + 1;
            this._queueVersions.set(queue, nextVer);
            (queue as RenderQueue & { __webgpuQueueVersion?: number }).__webgpuQueueVersion = nextVer;
        }
        if (eligible && this.canCacheQueues()) {
            this._snapshot = this.captureFrame(rg, pplSceneData, previous);
        }
        return false;
    }

    public override clear (): void {
        this._snapshot = null;
        super.clear();
    }

    private canCacheQueues (): boolean {
        return this.lightBoundsCullings.size === 0 && this.renderQueues.every((queue) => (
            queue.opaqueInstancingQueue.instanceBuffers.length === 0 && queue.transparentInstancingQueue.instanceBuffers.length === 0
        ));
    }

    private canReuse (rg: RenderGraph, pplSceneData: PipelineSceneData, snapshot: FrameSnapshot): boolean {
        const { skybox } = pplSceneData;
        const vertices = this._sceneVertices;
        if (vertices.length !== snapshot.scenes.length || this.enableLightCulling !== snapshot.enableLightCulling || !this.canCacheQueues()
            || !sameShadows(pplSceneData, snapshot.shadows) || skybox.enabled !== snapshot.skyboxEnabled
            || skybox.model !== (snapshot.skyboxModel?.model ?? null)
            || (skybox.model && !sameModel(skybox.model, snapshot.skyboxModel!))) return false;
        for (let i = 0; i < vertices.length; ++i) {
            const v = vertices[i];
            const phaseID = rg.value(RenderGraphValue.Queue, rg.getParent(v)).phaseID;
            if (!sameScene(rg.value(RenderGraphValue.Scene, v), phaseID, snapshot.scenes[i])) return false;
        }
        for (const [scene, saved] of snapshot.models) {
            const models = scene.models;
            if (models.length !== saved.models.length) return false;
            for (let i = 0; i < models.length; ++i) {
                if (!sameModel(models[i], saved.models[i])) return false;
            }
        }
        return true;
    }

    private captureFrame (rg: RenderGraph, pplSceneData: PipelineSceneData, previous: FrameSnapshot | null): FrameSnapshot {
        const { skybox } = pplSceneData;
        const models = new Map<RenderScene, ModelSnapshot>();
        const scenes = this._sceneVertices.map((v) => {
            const data = rg.value(RenderGraphValue.Scene, v);
            if (data.scene && !models.has(data.scene)) {
                models.set(data.scene, captureModels(data.scene, previous?.models.get(data.scene)));
            }
            return captureScene(data, rg.value(RenderGraphValue.Queue, rg.getParent(v)).phaseID);
        });
        // 全局 instancePool 可能被其他 SceneCulling 重置，缓存队列需要保留自己的 DrawInstance。
        for (const queue of this.renderQueues) {
            queue.opaqueQueue.instances = queue.opaqueQueue.instances.map((instance) => new DrawInstance(
                instance.subModel, instance.priority, instance.hash, instance.depth, instance.shaderID, instance.passIndex,
            ));
        }
        return {
            enableLightCulling: this.enableLightCulling,
            shadows: captureShadows(pplSceneData, scenes.some((scene) => scene.directional !== null)),
            skyboxEnabled: skybox.enabled,
            skyboxModel: skybox.model ? captureModel(skybox.model) : null,
            scenes,
            models,
            cachedQueries: this._sceneVertices.map((v) => this.renderQueueQueryIndex.get(v)),
        };
    }
}
