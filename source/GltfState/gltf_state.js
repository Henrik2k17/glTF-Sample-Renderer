import { GraphController } from "../gltf/interactivity.js";
import { UserCamera } from "../gltf/user_camera.js";
import { AnimationTimer } from "./animation_timer.js";
import { PhysicsController } from "./physics_controller.js";

/**
 * GltfState containing a state for visualization in GltfView
 */
class GltfState {
    /**
     * GltfState represents all state that can be visualized in a view. You could have
     * multiple GltfStates configured and switch between them on demand.
     * @param {*} view GltfView to which this state belongs
     */
    constructor(view) {
        /** loaded gltf data @see ResourceLoader.loadGltf */
        this.gltf = undefined;
        /** loaded environment data @see ResourceLoader.loadEnvironment */
        this.environment = undefined;
        /** user camera @see UserCamera, convenient camera controls */
        this.userCamera = new UserCamera();
        /** gltf scene that is visible in the view */
        this.sceneIndex = 0;
        /**
         * index of the camera node that is used to render the view. a
         * value of 'undefined' enables the user camera
         */
        this.cameraNodeIndex = undefined;
        /** indices of active animations */
        this.animationIndices = [];
        /**
         * Per animation time in seconds, keyed by animation index. Active animations with an
         * entry are evaluated at this time instead of the animation timer (e.g. for scrubbing).
         */
        this.animationTimeOverrides = new Map();
        /** animation timer allows to control the animation time */
        this.animationTimer = new AnimationTimer();
        /** KHR_materials_variants */
        this.variant = undefined;

        /** the graph controller allows selecting and playing graphs from KHR_interactivity */
        this.graphController = new GraphController();

        /** callback for selection: (selectionInfo : {
         * node,
         * primitiveIndex, (index of the picked primitive in the node's mesh)
         * position,
         * rayOrigin,
         * controller }) => {} */
        this.selectionCallback = undefined;

        /** callback for hovering: (hoverInfo : { node, controller }) => {} */
        this.hoverCallback = undefined;

        /** If the renderer should compute selection information in the next frame. Is automatically reset after the frame is rendered */
        this.triggerSelection = false;
        /** If the renderer should compute hover information in the next frame. */
        this.enableHover = false;

        /* Array of screen positions for selection. Currently only one is supported. */
        this.selectionPositions = [{ x: undefined, y: undefined }];

        /* Array of screen positions for hovering. Currently only one is supported. */
        this.hoverPositions = [{ x: undefined, y: undefined }];

        /** Indices of nodes drawn with a highlight tint, e.g. the node selected in an inspector */
        this.highlightedNodeIndices = new Set();

        /** Indices of materials whose primitives are drawn with the highlight tint, e.g. in a material debugger */
        this.highlightedMaterialIndices = new Set();

        /** Lines drawn over the scene, fainter where hidden: [{ color: [r, g, b], positions: Float32Array }], world space */
        this.overlayLines = [];

        /** Node index -> factor the emissive of the node's primitives is multiplied with (1 when not set) */
        this.nodeEmissiveScales = new Map();

        /**
         * When set, only the primitives of these nodes can be picked (selection and hover),
         * also MSFS invisible ones (ASOBO_material_invisible) that are not drawn, e.g. the mouse
         * rect meshes of model behaviors. Replace the set (don't change it in place) so the
         * renderer notices.
         */
        this.pickingNodeIndices = undefined;

        /** If set, only primitives with one of these material indices are drawn and pickable */
        this.isolatedMaterialIndices = undefined;

        /** Primitives with one of these material indices are neither drawn nor pickable. Assign a new set to apply changes. */
        this.hiddenMaterialIndices = new Set();
        /** Increased when materials are replaced (GltfView.replaceMaterial): draw lists are rebuilt */
        this.materialsVersion = 0;

        /* the physics controller allows selecting and controlling different physics engines */
        this.physicsController = new PhysicsController();
        /** Indicates whether the view needs to be redrawn, currently used to indicate new sorting orders for gaussian splatting */
        this.needsRedraw = false;

        /** parameters used to configure the rendering */
        this.renderingParameters = {
            /** morphing between vertices */
            morphing: true,
            /** skin / skeleton */
            skinning: true,

            /** enabled extensions */
            enabledExtensions: {
                /** KHR_materials_clearcoat adds a clear coat layer on top of the glTF base material */
                KHR_materials_clearcoat: true,
                /** KHR_materials_sheen adds a sheen layer on top of the glTF base material */
                KHR_materials_sheen: true,
                /** KHR_materials_transmission adds physical-based transparency */
                KHR_materials_transmission: true,
                /** KHR_materials_volume adds support for volumetric materials. Used together with KHR_materials_transmission and KHR_materials_diffuse_transmission */
                KHR_materials_volume: true,
                /** KHR_materials_volume_scatter allows the simulation of scattering light inside a volume. Used together with KHR_materials_volume */
                KHR_materials_volume_scatter: true,
                /** KHR_materials_ior makes the index of refraction configurable */
                KHR_materials_ior: true,
                /** KHR_materials_specular allows configuring specular color (f0 color) and amount of specular reflection */
                KHR_materials_specular: true,
                /** KHR_materials_iridescence adds a thin-film iridescence effect */
                KHR_materials_iridescence: true,
                /** KHR_materials_diffuse_transmission allows light to pass diffusely through the material */
                KHR_materials_diffuse_transmission: true,
                /** KHR_materials_anisotropy defines microfacet grooves in the surface, stretching the specular reflection on the surface */
                KHR_materials_anisotropy: true,
                /** KHR_materials_dispersion defines configuring the strength of the angular separation of colors (chromatic abberation) */
                KHR_materials_dispersion: true,
                /** KHR_materials_emissive_strength enables emissive factors larger than 1.0 */
                KHR_materials_emissive_strength: true,
                /** KHR_materials_retroreflection adds a retroreflective response to the metallic and dielectric BRDFs */
                KHR_materials_retroreflection: true,
                /** KHR_interactivity enables execution of a behavior graph */
                KHR_interactivity: true,
                /** KHR_node_hoverability enables hovering over nodes */
                KHR_node_hoverability: true,
                /** KHR_node_selectability enables selecting nodes */
                KHR_node_selectability: true,
                /** KHR_node_visibility enables controlling the visibility of nodes */
                KHR_node_visibility: true,
                /** KHR_gaussian_splatting */
                KHR_gaussian_splatting: true
            },
            /** clear color expressed as list of floats in the range [0, 1] */
            clearColor: [0.22, 0.25, 0.29, 1],
            /** exposure factor */
            exposure: 1.0,
            /** KHR_lights_punctual */
            usePunctual: true,
            /** image based lighting */
            useIBL: true,
            /** image based lighting intensity */
            iblIntensity: 1.0,
            /** render the environment map in the background */
            renderEnvironmentMap: true,
            /** apply blur to the background environment map */
            blurEnvironmentMap: true,
            /** which tonemap to use, use KHR_PBR_NEUTRAL for best color reproduction */
            toneMap: GltfState.ToneMaps.KHR_PBR_NEUTRAL,
            /** render some debug output channes, such as for example the normals */
            debugOutput: GltfState.DebugOutput.NONE,
            /**
             * By default the front face of the environment is +Z (90)
             * Front faces:
             * +X = 0
             * +Z = 90
             * -X = 180
             * -Z = 270
             */
            environmentRotation: 90.0,
            /** If this is set to true, directional lights will be generated if IBL is disabled */
            useDirectionalLightsWithDisabledIBL: false,
            /** MSAA used for cases which are not handled by the browser (e.g. Transmission)*/
            internalMSAA: 4,
            /** Use RGBA16F floating-point main framebuffer instead of RGBA8 */
            floatingPointFramebuffer: true,
            /** Render MSFS helper geometry (invisible and environment occluder materials), e.g. collision shells */
            showMsfsInvisibleMaterials: false,
            /** Skip primitives whose bounding box is outside the view frustum */
            frustumCulling: true,
            /** Use the MSFS night emissive multipliers (ASOBO_material_emissive) instead of the day ones */
            msfsNightLighting: false,
            /** Multiplies the emissive of every material (to tune emissive brightness) */
            emissiveMultiplier: 1,
            /** Fade the dielectric F0 out above roughness 0.5 like MSFS: F0 * (1 - saturate(2r - 1)) */
            msfsF0Fade: false,
            /** Linear RGB tint for highlightedNodeIndices */
            highlightColor: [1.0, 0.45, 0.05],
            /** How strongly the highlight tint replaces the shaded colour, 0 to 1 */
            highlightStrength: 0.55,
            /** Draw MSFS collision gizmos and fade volumes (ASOBO_gizmo_object, ASOBO_fade_object) as wireframes */
            showMsfsColliders: true,
            /** Draw MSFS lights and sky portals as wireframe cones */
            showMsfsLights: false
        };

        // retain a reference to the view with which the state was created, so that it can be validated
        this._view = view;
    }
}

/**
 * ToneMaps enum for the different tonemappings that are supported
 * by gltf sample viewer
 */
GltfState.ToneMaps = {
    /** Khronos PBR neutral tone mapping, see https://github.com/KhronosGroup/ToneMapping, https://modelviewer.dev/examples/tone-mapping */
    KHR_PBR_NEUTRAL: "Khronos PBR Neutral",
    /** ACES sRGB RRT+ODT implementation for 3D Commerce based on Stephen Hill's implementation with a exposure factor of 1.0 / 0.6 */
    ACES_HILL_EXPOSURE_BOOST: "ACES Filmic Tone Mapping (Hill - Exposure Boost)",
    /** fast implementation of the ACES sRGB RRT+ODT based on Krzysztof Narkowicz' implementation*/
    ACES_NARKOWICZ: "ACES Filmic Tone Mapping (Narkowicz)",
    /** more accurate implementation of the ACES sRGB RRT+ODT based on Stephen Hill's implementation*/
    ACES_HILL: "ACES Filmic Tone Mapping (Hill)",
    /** MSFS 2024's SDR display curve: linear up to 0.22, then a soft roll-off */
    MSFS_SDR: "MSFS 2024 SDR curve",
    /** Linear mapping, clamped at 1.0 per channel */
    NONE: "None (Linear mapping, clamped at 1.0)"
};

/**
 * DebugOutput enum for selecting debug output channels
 * such as "NORMAL"
 */
GltfState.DebugOutput = {
    /** standard rendering - debug output is disabled */
    NONE: "None",

    /** generic debug outputs */
    generic: {
        /** output the texture coordinates 0 */
        UV_COORDS_0: "Texture Coordinates 0",
        /** output the texture coordinates 1 */
        UV_COORDS_1: "Texture Coordinates 1",
        /** output the vertex color (COLOR_0 rgb) */
        VERTEX_COLOR: "Vertex Color",
        /** output the vertex alpha (COLOR_0 a) */
        VERTEX_ALPHA: "Vertex Alpha",
        /** output the world space normals (i.e. with TBN applied) */
        NORMAL: "Normal Texture",
        /** output the normal from the TBN*/
        GEOMETRYNORMAL: "Geometry Normal",
        /** output the tangent from the TBN*/
        TANGENT: "Geometry Tangent",
        /** output the bitangent from the TBN */
        BITANGENT: "Geometry Bitangent",
        /** output the tangent w from the TBN (black corresponds to -1; white to 1*/
        TANGENTW: "Geometry Tangent W",
        /** output the world space normals (i.e. with TBN applied) */
        WORLDSPACENORMAL: "Shading Normal",
        /** output the alpha value */
        ALPHA: "Alpha",
        /** output the occlusion value (occlusion map, MSFS detail and extra occlusion combined) */
        OCCLUSION: "Occlusion (combined)",
        /** output the emissive value */
        EMISSIVE: "Emissive"
    },

    /** metallic roughness */
    mr: {
        /** output the base color value */
        BASECOLOR: "Base Color",
        /** output the metallic value from pbr metallic roughness */
        METALLIC: "Metallic",
        /** output the roughness value from pbr metallic roughness */
        ROUGHNESS: "Roughness"
    },

    /** KHR_materials_clearcoat */
    clearcoat: {
        /** output the clear coat strength */
        CLEARCOAT_FACTOR: "MSFS Clear Coat Strength",
        /** output the clear coat roughness */
        CLEARCOAT_ROUGHNESS: "MSFS Clear Coat Roughness",
        /** output the clear coat normal */
        CLEARCOAT_NORMAL: "MSFS Clear Coat Normal"
    },

    /** KHR_materials_sheen */
    sheen: {
        /** output the sheen color*/
        SHEEN_COLOR: "Sheen Color",
        /** output the sheen roughness*/
        SHEEN_ROUGHNESS: "Sheen Roughness"
    },

    /** KHR_materials_specular */
    specular: {
        /** output the specular strength*/
        SPECULAR_FACTOR: "Specular Strength",
        /** output the specular color*/
        SPECULAR_COLOR: "Specular Color"
    },

    /** KHR_materials_transmission */
    transmission: {
        /** output the transmission strength*/
        TRANSMISSION_FACTOR: "Transmission Strength",
        /** output the volume thickness*/
        VOLUME_THICKNESS: "Volume Thickness"
    },

    /** KHR_materials_diffuse_tranmission */
    diffuseTransmission: {
        /** output the diffuse tranmission strength */
        DIFFUSE_TRANSMISSION_FACTOR: "Diffuse Transmission Strength",
        /** output the diffuse tranmission color factor */
        DIFFUSE_TRANSMISSION_COLOR_FACTOR: "Diffuse Transmission Color"
    },

    /** KHR_materials_iridescence */
    iridescence: {
        /** output the iridescence strength*/
        IRIDESCENCE_FACTOR: "MSFS Iridescent Strength",
        /** output the iridescence thickness*/
        IRIDESCENCE_THICKNESS: "MSFS Iridescent Thickness"
    },

    /** KHR_materials_retroreflection */
    retroreflection: {
        /** output the retroreflection strength*/
        RETROREFLECTION_FACTOR: "Retroreflection Strength"
    },

    /** KHR_materials_anisotropy */
    anisotropy: {
        /** output the anisotropic strength*/
        ANISOTROPIC_STRENGTH: "Anisotropic Strength",
        /** output final direction as defined by the anisotropyTexture and rotation*/
        ANISOTROPIC_DIRECTION: "Anisotropic Direction"
    },

    volumeScatter: {
        /** output the multi-scatter color */
        MULTI_SCATTER_COLOR: "Multi-Scatter Color",
        /** output the single-scatter color */
        SINGLE_SCATTER_COLOR: "Single-Scatter Color",
        /** output for the pre scatter pass, which collects all lighting contribution for scattering */
        PRE_SCATTER_PASS: "Pre-Scatter Pass"
    },

    /** MSFS (ASOBO_*) material features, see msfs_material.js */
    msfs: {
        MSFS_UV0_TILED: "MSFS UV0 with UV Options (wrapped)",
        MSFS_DETAIL_COLOR: "MSFS Detail Color",
        MSFS_DETAIL_MASK: "MSFS Detail Mask / Blend",
        MSFS_DETAIL_NORMAL: "MSFS Detail Normal",
        MSFS_DETAIL_OCCLUSION: "MSFS Detail Occlusion",
        MSFS_DETAIL_ROUGHNESS: "MSFS Detail Roughness",
        MSFS_DETAIL_METALLIC: "MSFS Detail Metallic",
        MSFS_EXTRA_OCCLUSION: "MSFS Extra Occlusion",
        MSFS_DIRT: "MSFS Dirt Blend",
        MSFS_TIRE: "MSFS Tire Mud (R) / Dust (G)",
        MSFS_PEARL: "MSFS Pearlescent Ramp",
        MSFS_DECAL_WEIGHTS: "MSFS Decal Color (R) / Normal (G) Weight",
        MSFS_DECAL_RELIGHT: "MSFS Decal Relight",
        MSFS_PARALLAX: "MSFS Parallax Room UV (RG) / Glass (B)",
        MSFS_DRAW_ORDER: "MSFS Draw Order"
    },

    gaussianSplatting: {
        /** output the spherical harmonics degree 0 */
        SH_DEGREE_0: "SH Degree 0",
        /** output the spherical harmonics degree 0-1 */
        SH_DEGREE_1: "SH Degree 1",
        /** output the spherical harmonics degree 0-2 */
        SH_DEGREE_2: "SH Degree 2",
        /** output the spherical harmonics degree 0-3 */
        SH_DEGREE_3: "SH Degree 3"
    }
};

export { GltfState };
