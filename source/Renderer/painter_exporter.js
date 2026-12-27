import { mat3, mat4, vec3 } from "gl-matrix";
import {
    GlbExporter,
    readAccessor,
    restValue,
    minMax,
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT
} from "./gltf_exporter.js";

// GLB for Substance 3D Painter, whose importer (checked with 12.2) makes a texture set per
// material and fills it with the material's textures. It differs from the Blender export where
// that importer doesn't follow glTF, or MSFS materials don't:
// - Skins are ignored, so skinned meshes are written in the pose shown. Animations are left out,
//   as is everything else Painter doesn't read (KHR material extensions, further vertex data).
// - Only UV0 is read: textures on another UV set would end up in the wrong place, so they are
//   left out (e.g. ASOBO_extra_occlusion).
// - Colour factors are taken as sRGB values, so they are written sRGB encoded.
// - Alpha becomes opacity whatever the alpha mode says, so only alpha materials keep it.
// - A geometry decal can blend its colour and its normals separately (e.g. rivets that only add
//   normals): the factors are written as extras for the Painter plugin's decal shader.
// - Compiled MSFS packages store occlusion as a square root in the comp map's red channel.
// Texture sets are identified by name: identical materials (packages repeat them per model) are
// merged and the other names made unique, in characters Painter keeps.

/** Largest texture side Painter works with. */
const MaxPainterTextureSize = 4096;

const VertexAttributes = ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"];
const TriangleModes = [4, 5, 6]; // triangles, strip, fan

function encodeSRGB(value) {
    const c = Math.min(Math.max(value, 0), 1);
    const encoded = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Number(encoded.toFixed(6)); // exactly 1 for white: other factors add an effect in Painter
}

class PainterGlbExporter extends GlbExporter {
    constructor(gltf, options) {
        const size = options.maxTextureSize || MaxPainterTextureSize;
        super(gltf, {
            ...options,
            maxTextureSize: Math.min(size, MaxPainterTextureSize),
            isPrimitiveShown: (primitive) =>
                TriangleModes.includes(primitive.mode) &&
                primitive.attributes.POSITION !== undefined &&
                options.isPrimitiveShown(primitive)
        });
        this.materialsByJson = new Map(); // material JSON -> exported material
        this.otherUVTextures = new Set(); // texture infos left out
    }

    async export() {
        for (const node of this.meshNodes()) {
            const skinned = node.skin !== undefined;
            const mesh = skinned ? this.writeSkinnedMesh(node) : this.writeMesh(node.mesh);
            if (mesh === undefined) {
                continue;
            }
            const json = { name: node.name, mesh };
            if (!skinned) {
                json.matrix = Array.from(node.getRenderedWorldTransform());
            }
            this.json.nodes.push(json);
        }
        this.json.scenes.push({ nodes: this.json.nodes.map((_, i) => i) });
        this.nameMaterials();
        if (this.otherUVTextures.size > 0) {
            this.warnings.push(
                `${this.otherUVTextures.size} texture(s) on a second UV set, which Painter doesn't support, were left out.`
            );
        }
        await this.writeImages();
        return this.toGlb();
    }

    /** What the export would contain, without reading geometry or textures. */
    summarize() {
        const materials = new Set();
        let triangles = 0;
        for (const node of this.meshNodes()) {
            for (const primitive of this.shownPrimitives(this.gltf.meshes[node.mesh])) {
                const { indices, attributes, mode } = primitive;
                const count = this.gltf.accessors[indices ?? attributes.POSITION].count;
                triangles += mode === 4 ? Math.floor(count / 3) : Math.max(count - 2, 0);
                materials.add(this.writeMaterial(primitive.material));
            }
        }
        return { textureSets: materials.size, triangles };
    }

    meshNodes() {
        const scene = this.gltf.scenes[this.options.sceneIndex];
        return this.gltf.nodes.filter(
            (node) =>
                node.mesh !== undefined && node.scene === scene && this.options.shownNodes.has(node)
        );
    }

    shownPrimitives(mesh) {
        return mesh.primitives.filter((primitive) => this.options.isPrimitiveShown(primitive));
    }

    /**
     * @param {object} [vertices] Attribute name -> Float32Array to write instead of the
     *   primitive's own data (see bakeVertices).
     */
    writePrimitive(primitive, vertices = {}) {
        const attributes = {};
        for (const name of VertexAttributes) {
            if (vertices[name] !== undefined) {
                attributes[name] = this.writeVertices(name, vertices[name]);
            } else if (primitive.attributes[name] !== undefined) {
                attributes[name] = this.writeAttribute(name, primitive.attributes[name]);
            }
        }
        const json = { attributes, mode: primitive.mode };
        if (primitive.indices !== undefined) {
            json.indices = this.writeAccessor(primitive.indices, { target: ELEMENT_ARRAY_BUFFER });
        }
        const material = this.writeMaterial(primitive.material);
        if (material !== undefined) {
            json.material = material;
        }
        return json;
    }

    writeVertices(name, data) {
        const components = name === "TANGENT" ? 4 : 3;
        this.json.accessors.push({
            bufferView: this.binary.addBufferView(data, { target: ARRAY_BUFFER }),
            componentType: FLOAT,
            count: data.length / components,
            type: `VEC${components}`,
            ...(name === "POSITION" ? minMax(data, components) : {})
        });
        return this.json.accessors.length - 1;
    }

    /** The node's skinned mesh, posed as the shaders do it: world space vertices. */
    writeSkinnedMesh(node) {
        const mesh = this.gltf.meshes[node.mesh];
        const joints = this.jointMatrices(this.gltf.skins[node.skin]);
        const primitives = this.shownPrimitives(mesh).map((primitive) =>
            this.writePrimitive(primitive, this.bakeVertices(node, primitive, joints))
        );
        if (primitives.length === 0) {
            return undefined;
        }
        this.json.meshes.push({ name: mesh.name, primitives });
        return this.json.meshes.length - 1;
    }

    jointMatrices(skin) {
        const gltf = this.gltf;
        const inverseBind =
            skin.inverseBindMatrices === undefined
                ? undefined
                : readAccessor(gltf, gltf.accessors[skin.inverseBindMatrices], true);
        return skin.joints.map((joint, i) => {
            const matrix = mat4.clone(gltf.nodes[joint].getRenderedWorldTransform());
            return inverseBind === undefined
                ? matrix
                : mat4.multiply(matrix, matrix, inverseBind.subarray(i * 16, i * 16 + 16));
        });
    }

    /** World space POSITION, NORMAL and TANGENT of a primitive of a skinned mesh. */
    bakeVertices(node, primitive, joints) {
        const read = (name, normalized = true) => {
            const accessor = this.gltf.accessors[primitive.attributes[name]];
            return accessor && readAccessor(this.gltf, accessor, normalized);
        };
        const influences = ["0", "1"]
            .map((set) => [read(`JOINTS_${set}`, false), read(`WEIGHTS_${set}`)])
            .filter(([indices, weights]) => indices !== undefined && weights !== undefined);
        const [position, normal, tangent] = ["POSITION", "NORMAL", "TANGENT"].map((name) => {
            const data = read(name);
            return data && Float32Array.from(data); // baked in place
        });

        const matrix = mat4.clone(node.getRenderedWorldTransform()); // when it has no joints
        const normalMatrix = mat3.normalFromMat4(mat3.create(), matrix) ?? mat3.create();
        const directionMatrix = mat3.fromMat4(mat3.create(), matrix);
        const v = vec3.create();
        const transform = (data, offset, apply) => {
            vec3.set(v, data[offset], data[offset + 1], data[offset + 2]);
            apply();
            data.set(v, offset);
        };
        for (let i = 0; i < position.length / 3; i++) {
            if (influences.length > 0) {
                matrix.fill(0);
                for (const [indices, weights] of influences) {
                    for (let k = i * 4; k < i * 4 + 4; k++) {
                        if (weights[k] !== 0) {
                            mat4.multiplyScalarAndAdd(
                                matrix,
                                matrix,
                                joints[indices[k]],
                                weights[k]
                            );
                        }
                    }
                }
                // null for a singular matrix (a part scaled to nothing): keep the last one
                mat3.normalFromMat4(normalMatrix, matrix);
                mat3.fromMat4(directionMatrix, matrix);
            }
            transform(position, i * 3, () => vec3.transformMat4(v, v, matrix));
            if (normal !== undefined) {
                transform(normal, i * 3, () =>
                    vec3.normalize(v, vec3.transformMat3(v, v, normalMatrix))
                );
            }
            if (tangent !== undefined) {
                transform(tangent, i * 4, () =>
                    vec3.normalize(v, vec3.transformMat3(v, v, directionMatrix))
                );
            }
        }
        return { POSITION: position, NORMAL: normal, TANGENT: tangent };
    }

    writeMaterial(materialIndex) {
        if (this.materialMap.has(materialIndex)) {
            return this.materialMap.get(materialIndex);
        }
        const index = super.writeMaterial(materialIndex);
        if (index === undefined) {
            return undefined;
        }
        const key = JSON.stringify(this.json.materials[index]);
        const existing = this.materialsByJson.get(key);
        if (existing === undefined) {
            this.materialsByJson.set(key, index);
            return index;
        }
        this.json.materials.pop();
        this.materialMap.set(materialIndex, existing);
        return existing;
    }

    materialJson(material) {
        const writeTexture = this.materialTextureWriter(material);
        const texture = (info, conversion) => {
            const texCoord =
                info?.extensions?.KHR_texture_transform?.texCoord ?? info?.texCoord ?? 0;
            if (info?.index !== undefined && texCoord !== 0) {
                this.otherUVTextures.add(info);
                return undefined;
            }
            return writeTexture(info, conversion);
        };
        const pbr = material.pbrMetallicRoughness;
        const [r, g, b, a] = restValue(pbr, "baseColorFactor");
        const isOpaque = material.alphaMode === "OPAQUE";
        const decal = material.msfs?.decalFactors; // colour, normal, emissive
        // Compiled packages: occlusion comes with the comp map (see initMsfsMaterial)
        const hasCompOcclusion = material.defines.includes("MSFS_COMP_OCCLUSION 1");
        const compConversion = hasCompOcclusion ? "squareRed" : "opaque";
        const emissive = restValue(material, "emissiveFactor");
        const brightest = Math.max(1, ...emissive);
        const json = {
            name: material.name,
            pbrMetallicRoughness: {
                baseColorFactor: [...[r, g, b].map(encodeSRGB), isOpaque ? 1 : a],
                metallicFactor: restValue(pbr, "metallicFactor"),
                roughnessFactor: restValue(pbr, "roughnessFactor"),
                baseColorTexture: texture(pbr.baseColorTexture, isOpaque ? "opaque" : undefined),
                metallicRoughnessTexture: texture(pbr.metallicRoughnessTexture, compConversion)
            },
            normalTexture: texture(material.normalTexture, this.normalMapConversion(material)),
            occlusionTexture: hasCompOcclusion
                ? texture(pbr.metallicRoughnessTexture, compConversion)
                : texture(material.occlusionTexture, "opaque"),
            emissiveTexture: texture(material.emissiveTexture, "opaque"),
            emissiveFactor: emissive.map((value) => encodeSRGB(value / brightest)),
            alphaMode: material.alphaMode,
            alphaCutoff:
                material.alphaMode === "MASK" ? restValue(material, "alphaCutoff") : undefined,
            doubleSided: material.doubleSided,
            extras: decal && { msfsDecal: { color: decal[0], normal: decal[1] } }
        };
        return JSON.parse(JSON.stringify(json)); // drops undefined members
    }

    /** Unique names, also when compared without case: Painter names exported files after them. */
    nameMaterials() {
        const used = new Set();
        for (const material of this.json.materials) {
            const base = (material.name ?? "").replace(/[^\w .-]/g, "_").trim() || "Material";
            let name = base;
            for (let i = 2; used.has(name.toLowerCase()); i++) {
                name = `${base}_${i}`;
            }
            used.add(name.toLowerCase());
            material.name = name;
        }
    }

    readImage(textureIndex, maxSize, conversion) {
        const pixelsOnly = conversion === "opaque" || conversion === "squareRed";
        const result = super.readImage(textureIndex, maxSize, pixelsOnly ? undefined : conversion);
        if (result !== undefined && pixelsOnly) {
            const { pixels } = result;
            for (let i = 0; i < pixels.length; i += 4) {
                pixels[i + 3] = 255;
                if (conversion === "squareRed") {
                    pixels[i] = (pixels[i] * pixels[i]) / 255; // clamped array: rounds
                }
            }
        }
        return result;
    }
}

export { PainterGlbExporter };
