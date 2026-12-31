import { mat3, vec2, vec3, vec4 } from "gl-matrix";
import { GltfObject } from "./gltf_object.js";
import { gltfTextureInfo } from "./texture.js";
import { isSquareRootNormal } from "../ResourceLoader/image_decoders.js";
import { getMsfsDrawOrder } from "./msfs.js";

// MSFS (ASOBO_*) material features that need their own shader paths. The maths follows Asobo's
// 3ds Max viewport shaders (MSFS 2024 SDK, MSFS2024_Material/Fx: core.fx and
// MSFS2024Material_Standard.fx), i.e. what artists see in 3ds Max, not the sim renderer itself.
// Field names and defaults follow the exporter (FlightSimMaterialExporter.cs).

/**
 * Base for MSFS material extensions with properties animatable through
 * ASOBO_property_animation (KHR_animation_pointer needs AnimatableProperty objects).
 * Subclasses set static animatedProperties and initial values in the constructor.
 */
class MsfsAnimatableExtension extends GltfObject {
    fromJson(json) {
        super.fromJson(json);
        this.json = json;
    }

    // Plain values for display (e.g. an inspector), without the animation bookkeeping.
    toJSON() {
        const json = { ...this.json };
        for (const key of this.constructor.animatedProperties) {
            json[key] = this[key];
        }
        return json;
    }
}

/**
 * ASOBO_material_UV_options. A missing tiling is the 3ds Max default of 1: packages have
 * materials with only the clamp flags (PMDG 777F), which a tiling of 0 would paint with one texel.
 */
class ASOBO_material_UV_options extends MsfsAnimatableExtension {
    static animatedProperties = ["UVOffsetU", "UVOffsetV", "UVTilingU", "UVTilingV", "UVRotation"];
    constructor() {
        super();
        this.clampUVX = false;
        this.clampUVY = false;
        this.clampUVZ = false;
        this.UVOffsetU = 0;
        this.UVOffsetV = 0;
        this.UVTilingU = 1;
        this.UVTilingV = 1;
        this.UVRotation = 0;
    }
}

/** ASOBO_material_dirt; the amount is animatable (e.g. driven by a sim variable). */
class ASOBO_material_dirt extends MsfsAnimatableExtension {
    static animatedProperties = ["dirtBlendAmount"];
    constructor() {
        super();
        this.dirtUvScale = 1;
        this.dirtBlendSharpness = 0;
        this.dirtBlendAmount = 0;
    }
}

/** ASOBO_material_tire; mud and dust states are animatable. */
class ASOBO_material_tire extends MsfsAnimatableExtension {
    static animatedProperties = ["tireMudAnimState", "tireDustAnimState"];
    constructor() {
        super();
        this.tireMudAnimState = 0;
        this.tireDustAnimState = 0;
    }
}

const AnimatableExtensions = { ASOBO_material_UV_options, ASOBO_material_dirt, ASOBO_material_tire };

/** Replaces the plain JSON of the animatable MSFS extensions on a material with their objects. */
function fromJsonMsfsMaterialExtensions(material, jsonExtensions) {
    for (const [name, ExtensionClass] of Object.entries(AnimatableExtensions)) {
        if (jsonExtensions[name] !== undefined) {
            material.extensions[name] = new ExtensionClass();
            material.extensions[name].fromJson(jsonExtensions[name]);
        }
    }
}

const AnimatedExtensionPointer = /^\/materials\/(\d+)\/extensions\/(ASOBO_material_\w+)\//;

/**
 * Adds the animatable MSFS extensions that animations target but the material lacks (e.g. the
 * DA62 C_Tire_Blurred, whose UV offset is animated without ASOBO_material_UV_options), so the
 * animation finds its property. Defaults are neutral: an identity UV transform, no dirt, no
 * mud/dust. Call before gltf.initGl.
 */
function addAnimatedMsfsMaterialExtensions(gltf) {
    for (const animation of gltf.animations ?? []) {
        for (const channel of animation.channels ?? []) {
            const pointer = channel.target?.extensions?.KHR_animation_pointer?.pointer;
            const match = AnimatedExtensionPointer.exec(pointer ?? "");
            const ExtensionClass = AnimatableExtensions[match?.[2]];
            const material = gltf.materials?.[Number(match?.[1])];
            if (ExtensionClass === undefined || material === undefined) {
                continue;
            }
            material.extensions ??= {};
            if (material.extensions[match[2]] !== undefined) {
                continue;
            }
            const extension = new ExtensionClass();
            extension.json = {};
            extension.addedForAnimation = true;
            material.extensions[match[2]] = extension;
        }
    }
}

/**
 * The UV0 transform of core.fx transformUV, in glTF UV space (V down; 3ds Max adds 1 to its
 * V-up coordinates for the same). Rotation is in degrees around the texture centre and is
 * applied before tiling; offset U is subtracted and offset V added.
 * @returns {mat3} Column-major matrix for vec3(uv, 1).
 */
function getMsfsUV0Transform(options) {
    const angle = (options.UVRotation * Math.PI) / 180;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const tilingU = options.UVTilingU;
    const tilingV = options.UVTilingV;
    // uv' = A * (uv - 0.5) + 0.5 + offset, with A = tiling * rotation (row-vector rotation in HLSL)
    const a00 = tilingU * c;
    const a01 = tilingU * s;
    const a10 = -tilingV * s;
    const a11 = tilingV * c;
    const tx = 0.5 - (a00 + a01) * 0.5 - options.UVOffsetU;
    const ty = 0.5 - (a10 + a11) * 0.5 + options.UVOffsetV;
    // prettier-ignore
    return mat3.fromValues(
        a00, a10, 0,
        a01, a11, 0,
        tx, ty, 1
    );
}

function isLoaded(gltf, textureInfo) {
    const texture = gltf.textures[textureInfo?.index];
    return gltf.images[texture?.source]?.isLoaded() === true;
}

function addTexture(material, gltf, json, samplerName, linear, define) {
    if (json === undefined || !isLoaded(gltf, json)) {
        return undefined;
    }
    const textureInfo = new gltfTextureInfo(undefined, 0, linear);
    textureInfo.fromJson(json);
    textureInfo.samplerName = samplerName;
    // Links the bound texture to its extension property, e.g. for a material debugger.
    textureInfo.sourceJson = json;
    material.textures.push(textureInfo);
    material.defines.push(define);
    return textureInfo;
}

/**
 * Registers the textures and defines of the MSFS material features. Call from
 * gltfMaterial.initGl. Sets material.msfs (uniform values) and material.msfsVertDefines.
 */
function initMsfsMaterial(material, gltf) {
    const ext = material.extensions ?? {};
    const msfs = {};
    material.msfs = msfs;
    material.msfsVertDefines = [];

    const uvOptions = ext.ASOBO_material_UV_options;
    if (uvOptions instanceof ASOBO_material_UV_options) {
        msfs.uvOptions = uvOptions;
        material.msfsVertDefines.push("MSFS_UV0_TRANSFORM 1");
        // Not part of the 3ds Max viewport shader: clamp-to-edge addressing of the UV0
        // textures, as the names describe (see getMsfsClampedTextures).
        msfs.clampU = uvOptions.clampUVX === true;
        msfs.clampV = uvOptions.clampUVY === true;
    }

    // Detail map. Any detail texture turns vertex alpha (times base color alpha) into the
    // detail mask instead of opacity. With a blend mask the detail replaces the base instead
    // of modulating it, painted in by vertex alpha.
    const detail = ext.ASOBO_material_detail_map;
    if (detail !== undefined) {
        const hasDetail =
            detail.detailColorTexture !== undefined ||
            detail.detailNormalTexture !== undefined ||
            detail.detailMetalRoughAOTexture !== undefined;
        if (hasDetail) {
            material.defines.push("MSFS_DETAIL_MAP 1");
        }
        const blendMaskMissing =
            detail.blendMaskTexture !== undefined && !isLoaded(gltf, detail.blendMaskTexture);
        // Without its mask a blend detail would wrongly show as an overlay, so leave it out.
        if (!blendMaskMissing) {
            msfs.blendMask = addTexture(material, gltf, detail.blendMaskTexture, "u_MsfsBlendMaskSampler", true, "MSFS_BLEND_MASK 1");
            // Sampled raw: as an overlay 0.5 is neutral; as a blend color it is decoded in the shader.
            msfs.detailColor = addTexture(material, gltf, detail.detailColorTexture, "u_MsfsDetailColorSampler", true, "MSFS_DETAIL_COLOR_MAP 1");
            msfs.detailNormal = addTexture(material, gltf, detail.detailNormalTexture, "u_MsfsDetailNormalSampler", true, "MSFS_DETAIL_NORMAL_MAP 1");
            const compressed = gltf.images[gltf.textures[msfs.detailNormal?.index]?.source]?.image?.compressed;
            if (compressed?.format === "BC5_SNORM") {
                material.defines.push("MSFS_DETAIL_NORMAL_SNORM 1");
            }
            if (isSquareRootNormal(compressed)) {
                material.defines.push("MSFS_DETAIL_NORMAL_SQUARE_ROOT 1");
            }
        }
        // A blend mask also flattens the base normal map where the detail shows.
        if (msfs.detailNormal !== undefined || (msfs.blendMask !== undefined && material.normalTexture !== undefined)) {
            material.defines.push("MSFS_DETAIL_AFFECTS_NORMAL 1");
        }
        msfs.detailUVScale = detail.UVScale ?? 1;
        msfs.blendThreshold = detail.blendThreshold ?? 0;
        // detailMetalRoughAOTexture: added to the base occlusion/roughness/metallic around 0.5 as
        // the SDK documents it (the 3ds Max viewport shader ignores it); see applyMsfsDetailComp.
        msfs.detailComp = addTexture(material, gltf, detail.detailMetalRoughAOTexture, "u_MsfsDetailCompSampler", true, "MSFS_DETAIL_COMP_MAP 1");
    }

    // Surface effects, in the Max shader's order: pearlescent, dirt, tire.
    const pearl = ext.ASOBO_material_pearlescent;
    if (pearl !== undefined) {
        msfs.pearl = vec3.fromValues(pearl.pearlShift ?? 0, pearl.pearlRange ?? 0, pearl.pearlBrightness ?? 0);
        material.defines.push("MSFS_PEARLESCENT 1");
    }

    const dirt = ext.ASOBO_material_dirt;
    if (dirt instanceof ASOBO_material_dirt) {
        // Raw (gamma space) like the rest of the surface effect maths; see applyMsfsSurfaceEffects.
        msfs.dirtColor = addTexture(material, gltf, dirt.dirtTexture, "u_MsfsDirtSampler", true, "MSFS_DIRT 1");
        if (msfs.dirtColor !== undefined) {
            msfs.dirt = dirt;
            msfs.dirtORM = addTexture(material, gltf, dirt.dirtOcclusionRoughnessMetallicTexture, "u_MsfsDirtORMSampler", true, "MSFS_DIRT_ORM_MAP 1");
        }
    }

    // tireMudCutoutTexture and tireMudNormalTexture are not used by the Max viewport shader.
    const tire = ext.ASOBO_material_tire;
    if (tire instanceof ASOBO_material_tire) {
        msfs.tireDetails = addTexture(material, gltf, tire.tireDetailsTexture, "u_MsfsTireDetailsSampler", true, "MSFS_TIRE 1");
        if (msfs.tireDetails !== undefined) {
            msfs.tire = tire;
        }
    }

    if (msfs.pearl !== undefined || msfs.dirt !== undefined || msfs.tire !== undefined) {
        material.defines.push("MSFS_SURFACE_EFFECTS 1");
    }

    // Parallax window; the room atlas is a color texture (the Max shader decodes it to linear).
    const parallax = ext.ASOBO_material_parallax_window;
    if (parallax !== undefined) {
        msfs.room = addTexture(material, gltf, parallax.behindWindowMapTexture, "u_MsfsRoomSampler", false, "MSFS_PARALLAX_WINDOW 1");
        if (msfs.room !== undefined) {
            // exporter defaults
            msfs.parallax = vec4.fromValues(
                parallax.roomSizeXScale ?? 0.5,
                parallax.roomSizeYScale ?? 0.5,
                parallax.parallaxScale ?? 0,
                Math.max(1, parallax.roomNumberXY ?? 5)
            );
            if (parallax.corridor === true) {
                material.defines.push("MSFS_PARALLAX_CORRIDOR 1");
            }
        }
    }

    // Geometry decal blend factors (exporter default 1), see the end of pbr.frag. Metallic,
    // roughness and occlusion factors have no forward-rendering equivalent and are ignored.
    const decal = ext.ASOBO_material_geometry_decal;
    if (decal !== undefined && material.alphaMode === "BLEND") {
        msfs.decalFactors = vec3.fromValues(
            decal.baseColorBlendFactor ?? 1,
            decal.normalBlendFactor ?? 1,
            decal.emissiveBlendFactor ?? 1
        );
        material.defines.push("MSFS_DECAL_BLEND 1");
    }

    msfs.extraOcclusion = addTexture(
        material,
        gltf,
        ext.ASOBO_extra_occlusion?.extraOcclusionTexture,
        "u_MsfsExtraOcclusionSampler",
        true,
        "MSFS_EXTRA_OCCLUSION_MAP 1"
    );
    // An image the package builder hasn't compiled yet, used by a compiled glTF (the sources of a
    // livery): its occlusion isn't stored as a square root (marked by the viewer).
    const imageOf = (textureIndex) => gltf.images[gltf.textures[textureIndex]?.source];
    const isUncompiled = (image) => image?.extras?.msfsUncompiled === true;

    // Compiled packages point the occlusion texture at the extra occlusion map (stored as
    // sqrt(AO)); the shader then reads it once and squares it (see pbr.frag). For any other
    // glTF with the same map in both slots that is what multiplying the two gave before.
    const extraJson = ext.ASOBO_extra_occlusion?.extraOcclusionTexture;
    if (
        msfs.extraOcclusion !== undefined &&
        material.occlusionTexture?.index === extraJson?.index &&
        (material.occlusionTexture?.texCoord ?? 0) === (extraJson?.texCoord ?? 0)
    ) {
        material.defines.push("MSFS_OCCLUSION_IS_EXTRA 1");
        if (isUncompiled(imageOf(extraJson?.index))) {
            material.defines.push("MSFS_EXTRA_OCCLUSION_LINEAR 1");
        }
    }

    // Compiled (KTX2) packages drop the occlusion texture: the sim takes AO from the comp map's
    // red channel, which the package builder stores as sqrt(AO) and the shader squares (shader
    // pack, ph_base_gbuffer). Source glTFs carry the comp map in the occlusion slot instead.
    const compImage = imageOf(material.pbrMetallicRoughness?.metallicRoughnessTexture?.index);
    if (
        (compImage?.image?.compressed?.container === "ktx2" || isUncompiled(compImage)) &&
        (material.occlusionTexture === undefined || material.defines.includes("MSFS_OCCLUSION_IS_EXTRA 1"))
    ) {
        material.defines.push("MSFS_COMP_OCCLUSION 1");
        if (isUncompiled(compImage)) {
            material.defines.push("MSFS_COMP_OCCLUSION_LINEAR 1");
        }
        // full strength unless ASOBO_occlusion_strength says otherwise (no occlusion texture to
        // carry glTF's strength)
        if (material.occlusionTexture === undefined) {
            msfs.occlusionStrength = 1;
        }
    }

    // 0..1 fades the occlusion in, 1..2 darkens towards black.
    const occlusionStrength = ext.ASOBO_occlusion_strength?.strength;
    if (occlusionStrength !== undefined) {
        msfs.occlusionStrength = occlusionStrength;
        material.defines.push("MSFS_OCCLUSION_STRENGTH 1");
    }
}

/**
 * For ASOBO_material_UV_options clamping: the material's UV0 textures that should be sampled
 * with clamp-to-edge, and on which axes. Detail map textures keep repeating, they tile by design.
 * @returns {{clampU: boolean, clampV: boolean, textures: Set<object>} | undefined}
 */
function getMsfsClampedTextures(material) {
    const msfs = material.msfs;
    if (msfs === undefined || !(msfs.clampU || msfs.clampV)) {
        return undefined;
    }
    const detailTextures = [msfs.detailColor, msfs.detailNormal, msfs.blendMask];
    const textures = new Set(
        material.textures.filter((info) => (info.texCoord ?? 0) === 0 && !detailTextures.includes(info))
    );
    return { clampU: msfs.clampU, clampV: msfs.clampV, textures };
}

/** Uploads the uniforms of initMsfsMaterial's features. Call after the core material uniforms. */
function updateMsfsMaterialUniforms(shader, material) {
    const msfs = material.msfs;
    if (msfs === undefined) {
        return;
    }
    shader.updateUniform("u_MsfsDrawOrder", getMsfsDrawOrder(material), false);
    if (msfs.uvOptions !== undefined) {
        shader.updateUniform("u_MsfsUV0Transform", getMsfsUV0Transform(msfs.uvOptions), false);
    }
    if (msfs.detailUVScale !== undefined) {
        shader.updateUniform("u_MsfsDetailUVScale", msfs.detailUVScale, false);
        shader.updateUniform("u_MsfsBlendThreshold", msfs.blendThreshold, false);
    }
    shader.updateUniform("u_MsfsDetailColorUVSet", msfs.detailColor?.texCoord, false);
    shader.updateUniform("u_MsfsDetailNormalUVSet", msfs.detailNormal?.texCoord, false);
    shader.updateUniform("u_MsfsDetailNormalScale", msfs.detailNormal?.scale, false);
    shader.updateUniform("u_MsfsBlendMaskUVSet", msfs.blendMask?.texCoord, false);
    shader.updateUniform("u_MsfsDetailCompUVSet", msfs.detailComp?.texCoord, false);
    shader.updateUniform("u_MsfsExtraOcclusionUVSet", msfs.extraOcclusion?.texCoord, false);
    if (msfs.occlusionStrength !== undefined) {
        shader.updateUniform("u_OcclusionStrength", msfs.occlusionStrength, false);
    }
    if (msfs.parallax !== undefined) {
        shader.updateUniform("u_MsfsParallax", msfs.parallax, false);
    }
    if (msfs.decalFactors !== undefined) {
        shader.updateUniform("u_MsfsDecalFactors", msfs.decalFactors, false);
    }
    if (msfs.pearl !== undefined) {
        shader.updateUniform("u_MsfsPearl", msfs.pearl, false);
    }
    // Vectors as typed arrays: updateUniform treats plain arrays as uniform arrays.
    if (msfs.dirt !== undefined) {
        const dirt = msfs.dirt;
        shader.updateUniform("u_MsfsDirt", vec3.fromValues(dirt.dirtUvScale, dirt.dirtBlendSharpness, dirt.dirtBlendAmount), false);
        shader.updateUniform("u_MsfsDirtUVSet", msfs.dirtColor.texCoord, false);
        shader.updateUniform("u_MsfsDirtORMUVSet", msfs.dirtORM?.texCoord, false);
    }
    if (msfs.tire !== undefined) {
        shader.updateUniform("u_MsfsTireState", vec2.fromValues(msfs.tire.tireMudAnimState, msfs.tire.tireDustAnimState), false);
        shader.updateUniform("u_MsfsTireDetailsUVSet", msfs.tireDetails.texCoord, false);
    }
}

export {
    addAnimatedMsfsMaterialExtensions,
    fromJsonMsfsMaterialExtensions,
    getMsfsUV0Transform,
    getMsfsClampedTextures,
    initMsfsMaterial,
    updateMsfsMaterialUniforms
};
