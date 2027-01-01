import { mat3, mat4, vec2, vec3 } from "gl-matrix";
import {
    GlbExporter,
    readAccessor,
    restValue,
    minMax,
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    CLAMP_TO_EDGE,
    fromTextureTransform
} from "./gltf_exporter.js";
import { moveToUVTile, triangleList, udimToTile } from "./uv_tiles.js";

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
// - Transparent surfaces can lie exactly on each other, e.g. a decal that only adds normals on the
//   one with its colour. Of surfaces at the same depth, the viewport loads the textures of one and
//   shows the others' blurred to a flat colour, so they are moved apart a little.
// - Compiled MSFS packages store occlusion as a square root in the comp map's red channel.
// - Several materials can become the tiles of one UDIM texture set. glTF can't describe that, so
//   the UDIM's material carries the original ones as extras for the Painter plugin.
// A lower LOD of the model is written like the model itself, but its materials get the names they
// have there (option "reference"), and its textures are empty: only their names matter.
// Texture sets are identified by name: identical materials (packages repeat them per model) are
// merged and the other names made unique, in characters Painter keeps.

/** Largest texture side Painter works with. */
const MaxPainterTextureSize = 4096;

/** Distance between transparent surfaces that lie exactly on each other, in metres. */
const LayerDistance = 0.0002;

const AttributeComponents = { POSITION: 3, NORMAL: 3, TANGENT: 4, TEXCOORD_0: 2 };
const VertexAttributes = Object.keys(AttributeComponents);
const UNSIGNED_INT = 5125;
const TriangleModes = [4, 5, 6]; // triangles, strip, fan

function encodeSRGB(value) {
    const c = Math.min(Math.max(value, 0), 1);
    const encoded = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Number(encoded.toFixed(6)); // exactly 1 for white: other factors add an effect in Painter
}

/** How an exported material is blended, as shown to the user (see summarize). */
function materialKind({ alphaMode, alphaCutoff, extras }) {
    if (alphaMode === "MASK") {
        return `cut-out at ${alphaCutoff}`;
    }
    if (alphaMode !== "BLEND") {
        return "opaque";
    }
    const decal = extras?.msfsDecal;
    return decal === undefined
        ? "transparent"
        : `decal, color ${Number(decal.color.toFixed(3))}, normal ${Number(decal.normal.toFixed(3))}`;
}

/** Files the textures of an exported material came from. */
const textureNames = ({ extras }) =>
    Object.values(extras?.msfsTextures ?? {}).filter((name) => typeof name === "string");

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
        this.placements = undefined; // with UDIMs: material index -> where its triangles go
        this.uncutTriangles = 0;
        this.layers = new Map(); // material index -> how many LayerDistances it is raised
    }

    async export() {
        this.writeMaterials();
        this.separateLayers();
        if (this.options.udims?.length > 0) {
            this.placeInUdims(this.options.udims);
        }
        for (const node of this.meshNodes()) {
            const skinned = node.skin !== undefined;
            const mesh = skinned ? this.writeSkinnedMesh(node) : this.writeMesh(node.mesh);
            if (mesh === undefined) {
                continue;
            }
            const json = { name: node.name, mesh };
            // the node's place in its MSFS package, to find it again when the names aren't unique
            if (node.extras?.msfsSource !== undefined) {
                const { path, index } = node.extras.msfsSource;
                json.extras = { msfsSource: { path, index } };
            }
            if (!skinned) {
                json.matrix = Array.from(node.getRenderedWorldTransform());
            }
            this.json.nodes.push(json);
        }
        this.json.scenes.push({ nodes: this.json.nodes.map((_, i) => i) });
        if (this.otherUVTextures.size > 0) {
            this.warnings.push(
                `${this.otherUVTextures.size} texture(s) on a second UV set, which Painter doesn't support, were left out.`
            );
        }
        if (this.uncutTriangles > 0) {
            this.warnings.push(
                `${this.uncutTriangles} triangle(s) repeat their texture too often for a UV tile and show it stretched.`
            );
        }
        await this.writeImages();
        return this.toGlb();
    }

    /**
     * What the export would contain, without reading geometry or textures.
     * @returns {{triangles: number, materials: {name: string, sourceName: string, kind: string, textures: string[], indices: number[]}[]}}
     *   sourceName: the name in the glTF, which several can have. kind: how the material is blended. A texture set has one shader, so only materials of the
     *   same kind can share a UDIM. indices: the glTF's materials, identical ones become one.
     */
    summarize() {
        const triangles = this.writeMaterials();
        const sources = [...this.materialMap];
        const materials = this.json.materials.map((material, written) => {
            const indices = sources
                .filter(([, index]) => index === written)
                .map(([source]) => source);
            return {
                name: material.name,
                sourceName: this.gltf.materials[indices[0]].name,
                kind: materialKind(material),
                textures: textureNames(material),
                indices
            };
        });
        return { triangles, materials };
    }

    /** Writes and names the materials of all shown meshes. Returns the number of triangles. */
    writeMaterials() {
        let triangles = 0;
        for (const node of this.meshNodes()) {
            for (const primitive of this.shownPrimitives(this.gltf.meshes[node.mesh])) {
                const { indices, attributes, mode } = primitive;
                const count = this.gltf.accessors[indices ?? attributes.POSITION].count;
                triangles += mode === 4 ? Math.floor(count / 3) : Math.max(count - 2, 0);
                this.writeMaterial(primitive.material);
            }
        }
        this.nameMaterials();
        return triangles;
    }

    /** Finds transparent materials with triangles in the same place and puts them on layers. */
    separateLayers() {
        const materialsByPlace = new Map(); // triangle centre -> material indices
        const neighbours = new Map(); // material index -> materials in the same place
        const center = vec3.create();
        for (const node of this.meshNodes()) {
            for (const primitive of this.shownPrimitives(this.gltf.meshes[node.mesh])) {
                const material = this.writeMaterial(primitive.material);
                if (this.json.materials[material]?.alphaMode !== "BLEND") {
                    continue;
                }
                if (!neighbours.has(material)) {
                    neighbours.set(material, new Set());
                }
                const { positions, matrix } = this.placedPositions(node, primitive);
                const triangles = this.readTriangles(primitive, positions.length / 3);
                for (let i = 0; i < triangles.length; i += 3) {
                    for (let axis = 0; axis < 3; axis++) {
                        center[axis] =
                            (positions[triangles[i] * 3 + axis] +
                                positions[triangles[i + 1] * 3 + axis] +
                                positions[triangles[i + 2] * 3 + axis]) /
                            3;
                    }
                    vec3.transformMat4(center, center, matrix);
                    const place = Array.from(center, (v) => Math.round(v * 1e4)).join();
                    const others = materialsByPlace.get(place);
                    if (others === undefined) {
                        materialsByPlace.set(place, [material]);
                    } else if (!others.includes(material)) {
                        for (const other of others) {
                            neighbours.get(material).add(other);
                            neighbours.get(other).add(material);
                        }
                        others.push(material);
                    }
                }
            }
        }
        // Decals without colour on top: they change the lighting of what is below
        const hasColor = (index) => this.json.materials[index].extras.msfsDecal?.color !== 0;
        const materials = [...neighbours.keys()].sort((a, b) => hasColor(b) - hasColor(a) || a - b);
        for (const material of materials) {
            const used = new Set(Array.from(neighbours.get(material), (m) => this.layers.get(m)));
            let layer = 0;
            while (used.has(layer)) {
                layer++;
            }
            this.layers.set(material, layer);
        }
    }

    /** Positions of a primitive and the matrix that takes them to world space. */
    placedPositions(node, primitive) {
        if (node.skin !== undefined) {
            const joints = this.jointMatrices(this.gltf.skins[node.skin]);
            const positions = this.bakeVertices(node, primitive, joints, ["POSITION"]).POSITION;
            return { positions, matrix: mat4.create() };
        }
        const accessor = this.gltf.accessors[primitive.attributes.POSITION];
        return {
            positions: readAccessor(this.gltf, accessor, true),
            matrix: node.getRenderedWorldTransform()
        };
    }

    /** Vertex indices of a primitive as a list of triangles. */
    readTriangles(primitive, vertexCount) {
        const indices =
            primitive.indices !== undefined
                ? readAccessor(this.gltf, this.gltf.accessors[primitive.indices], false)
                : Array.from({ length: vertexCount }, (_, i) => i);
        return triangleList(indices, primitive.mode);
    }

    /**
     * Replaces materials by UDIM materials. In a project with UV tiles all triangles have to lie
     * inside a tile, so the other materials are placed as well: in the first tile.
     * @param {{name: string, tiles: {udim: number, material: string}[]}[]} udims materials by
     *   their name in summarize(); those not shown are left out
     */
    placeInUdims(udims) {
        const materials = this.json.materials;
        // several with the same name only in a lower LOD, see nameLikeReference
        const indicesByName = new Map();
        materials.forEach(({ name }, i) =>
            indicesByName.set(name, [...(indicesByName.get(name) ?? []), i])
        );
        this.placements = materials.map((material) => ({
            json: material,
            tile: [0, 0],
            ...this.takeUVTransform(material)
        }));
        const udimMaterials = [];
        for (const { name, tiles } of udims) {
            const members = tiles.filter(({ material }) => indicesByName.has(material));
            if (members.length === 0) {
                continue;
            }
            const first = materials[indicesByName.get(members[0].material)[0]];
            const json = {
                name,
                alphaMode: first.alphaMode,
                alphaCutoff: first.alphaCutoff,
                doubleSided: members.some(({ material }) =>
                    indicesByName.get(material).some((index) => materials[index].doubleSided)
                ),
                extras: { ...first.extras, msfsTextures: undefined, msfsTiles: [] }
            };
            for (const { udim, material } of members) {
                const indices = indicesByName.get(material);
                const original = materials[indices[0]];
                if (materialKind(original) !== materialKind(first)) {
                    throw new Error(
                        `UDIM "${name}": ${material} (${materialKind(original)}) and ${first.name} (${materialKind(first)}) are blended differently and need separate UDIMs.`
                    );
                }
                json.extras.msfsTiles.push({ udim, material: original });
                for (const index of indices) {
                    this.placements[index].json = json;
                    this.placements[index].tile = udimToTile(udim);
                }
            }
            udimMaterials.push(json);
        }
        const members = new Set(this.placements.filter(({ json }) => udimMaterials.includes(json)));
        this.json.materials = [
            ...materials.filter((_, i) => !members.has(this.placements[i])),
            ...udimMaterials
        ];
        if (this.options.reference === undefined) {
            this.nameMaterials();
        }
        this.placements.forEach((placement) => {
            placement.index = this.json.materials.indexOf(placement.json);
        });
        this.extensionsUsed.delete("KHR_texture_transform");
    }

    /**
     * Removes the UV transform from a material's textures, to be applied to its UVs instead.
     * @returns {{transform?: mat3, clamped: [boolean, boolean]}}
     */
    takeUVTransform(material) {
        const infos = [
            material.pbrMetallicRoughness.baseColorTexture,
            material.pbrMetallicRoughness.metallicRoughnessTexture,
            material.normalTexture,
            material.occlusionTexture,
            material.emissiveTexture
        ].filter((info) => info !== undefined);
        const transforms = infos.map((info) => info.extensions?.KHR_texture_transform);
        if (new Set(transforms.map((transform) => JSON.stringify(transform))).size > 1) {
            this.warnings.push(
                `The textures of ${material.name} have different UV transforms; all use the first one.`
            );
        }
        infos.forEach((info) => delete info.extensions);
        const sampler = this.json.samplers[this.json.textures[infos[0]?.index]?.sampler];
        return {
            transform: transforms[0] && fromTextureTransform(transforms[0]),
            clamped: [sampler?.wrapS === CLAMP_TO_EDGE, sampler?.wrapT === CLAMP_TO_EDGE]
        };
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
        const material = this.writeMaterial(primitive.material);
        if (this.layers.get(material) > 0) {
            vertices = this.raiseVertices(
                primitive,
                vertices,
                this.layers.get(material) * LayerDistance
            );
        }
        if (this.placements !== undefined) {
            return this.writePlacedPrimitive(primitive, vertices, this.placements[material]);
        }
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
        if (material !== undefined) {
            json.material = material;
        }
        return json;
    }

    /** The vertices for writePrimitive, moved outwards. */
    raiseVertices(primitive, vertices, distance) {
        const [position, normal] = ["POSITION", "NORMAL"].map((name) => {
            const accessor = this.gltf.accessors[primitive.attributes[name]];
            return vertices[name] ?? (accessor && readAccessor(this.gltf, accessor, true));
        });
        if (normal === undefined) {
            return vertices;
        }
        return {
            ...vertices,
            POSITION: Float32Array.from(position, (v, i) => v + normal[i] * distance)
        };
    }

    /** A primitive with its UVs moved into the UV tile of its material (see placeInUdims). */
    writePlacedPrimitive(primitive, vertices, placement) {
        const { index, tile, transform, clamped } = placement ?? { tile: [0, 0] };
        const attributes = {};
        for (const name of VertexAttributes) {
            const accessor = this.gltf.accessors[primitive.attributes[name]];
            const data = vertices[name] ?? (accessor && readAccessor(this.gltf, accessor, true));
            if (data !== undefined) {
                attributes[name] = { data, components: AttributeComponents[name] };
            }
        }
        const vertexCount = attributes.POSITION.data.length / 3;
        attributes.TEXCOORD_0 ??= {
            data: new Float32Array(vertexCount * 2).fill(0.5),
            components: 2
        };
        if (transform !== undefined) {
            const uv = Float32Array.from(attributes.TEXCOORD_0.data);
            for (let i = 0; i < uv.length; i += 2) {
                const point = uv.subarray(i, i + 2);
                vec2.transformMat3(point, point, transform);
            }
            attributes.TEXCOORD_0.data = uv;
        }
        const moved = moveToUVTile(
            { indices: this.readTriangles(primitive, vertexCount), attributes },
            tile,
            clamped
        );
        this.uncutTriangles += moved.uncut;
        this.json.accessors.push({
            bufferView: this.binary.addBufferView(moved.indices, { target: ELEMENT_ARRAY_BUFFER }),
            componentType: UNSIGNED_INT,
            count: moved.indices.length,
            type: "SCALAR"
        });
        const json = { attributes: {}, indices: this.json.accessors.length - 1, mode: 4 };
        for (const [name, data] of Object.entries(moved.attributes)) {
            json.attributes[name] = this.writeVertices(name, data);
        }
        if (index !== undefined) {
            json.material = index;
        }
        return json;
    }

    writeVertices(name, data) {
        const components = AttributeComponents[name];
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

    /** World space attributes of a primitive of a skinned mesh: all three, or some of them. */
    bakeVertices(node, primitive, joints, names = ["POSITION", "NORMAL", "TANGENT"]) {
        const read = (name, normalized = true) => {
            const accessor = this.gltf.accessors[primitive.attributes[name]];
            return accessor && readAccessor(this.gltf, accessor, normalized);
        };
        const influences = ["0", "1"]
            .map((set) => [read(`JOINTS_${set}`, false), read(`WEIGHTS_${set}`)])
            .filter(([indices, weights]) => indices !== undefined && weights !== undefined);
        const [position, normal, tangent] = ["POSITION", "NORMAL", "TANGENT"].map((name) => {
            const data = names.includes(name) ? read(name) : undefined;
            return data && new Float32Array(data); // baked in place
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
                if (normal !== undefined) {
                    mat3.normalFromMat4(normalMatrix, matrix);
                }
                if (tangent !== undefined) {
                    mat3.fromMat4(directionMatrix, matrix);
                }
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
        const isSquareRoot =
            hasCompOcclusion && !material.defines.includes("MSFS_COMP_OCCLUSION_LINEAR 1");
        const compConversion = isSquareRoot ? "squareRed" : "opaque";
        const emissive = restValue(material, "emissiveFactor");
        const brightest = Math.max(1, ...emissive);
        const normalConversion = this.normalMapConversion(material);
        const json = {
            name: material.name,
            pbrMetallicRoughness: {
                baseColorFactor: [...[r, g, b].map(encodeSRGB), isOpaque ? 1 : a],
                metallicFactor: restValue(pbr, "metallicFactor"),
                roughnessFactor: restValue(pbr, "roughnessFactor"),
                baseColorTexture: texture(pbr.baseColorTexture, isOpaque ? "opaque" : undefined),
                metallicRoughnessTexture: texture(pbr.metallicRoughnessTexture, compConversion)
            },
            normalTexture: texture(material.normalTexture, normalConversion),
            occlusionTexture: hasCompOcclusion
                ? texture(pbr.metallicRoughnessTexture, compConversion)
                : texture(material.occlusionTexture, "opaque"),
            emissiveTexture: texture(material.emissiveTexture, "opaque"),
            emissiveFactor: emissive.map((value) => encodeSRGB(value / brightest)),
            alphaMode: material.alphaMode,
            alphaCutoff:
                material.alphaMode === "MASK" ? restValue(material, "alphaCutoff") : undefined,
            doubleSided: material.doubleSided
        };
        // The files the textures came from, for the Painter plugin to export them back to
        const fileName = (info) =>
            info && this.json.images[this.json.textures[info.index].source].name;
        const directX = normalConversion === "directx";
        const normal = fileName(json.normalTexture);
        json.extras = {
            msfsDecal: decal && { color: decal[0], normal: decal[1] },
            msfsTextures: {
                baseColor: fileName(json.pbrMetallicRoughness.baseColorTexture),
                comp: fileName(json.pbrMetallicRoughness.metallicRoughnessTexture),
                normal: directX ? normal?.replace(/_opengl$/, "") : normal, // renamed on conversion
                emissive: fileName(json.emissiveTexture),
                directX
            }
        };
        return JSON.parse(JSON.stringify(json)); // drops undefined members
    }

    /** Unique names, also when compared without case: Painter names exported files after them. */
    nameMaterials() {
        const used = new Set();
        const unnamed = this.nameLikeReference(used);
        for (const material of unnamed) {
            const base = (material.name ?? "").replace(/[^\w .-]/g, "_").trim() || "Material";
            let name = base;
            for (let i = 2; used.has(name.toLowerCase()); i++) {
                name = `${base}_${i}`;
            }
            used.add(name.toLowerCase());
            material.name = name;
        }
    }

    /**
     * Gives the materials the names they have in the export of the model itself (see summarize).
     * Those that only differ in what the reference doesn't tell get the same one.
     * @param {Set<string>} used gets the names of the reference, lower case
     * @returns {object[]} the materials it doesn't have
     */
    nameLikeReference(used) {
        const reference = this.options.reference ?? [];
        reference.forEach(({ name }) => used.add(name.toLowerCase()));
        return this.json.materials.filter((material) => {
            const textures = textureNames(material);
            const candidates = reference.filter(
                ({ sourceName, kind, textures: [baseColor] }) =>
                    sourceName === material.name &&
                    kind === materialKind(material) &&
                    baseColor === textures[0]
            );
            const isSame = (other) => other.textures.join() === textures.join();
            const match = candidates.find(isSame) ?? candidates[0];
            material.name = match?.name ?? material.name;
            return match === undefined;
        });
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
