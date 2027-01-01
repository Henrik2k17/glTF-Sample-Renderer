import { GL } from "../Renderer/webgl.js";
import { gltfAccessor } from "./accessor.js";

// Removing triangles of a loaded mesh: the primitive gets an index list of its own, its vertices
// stay. Nodes can share a mesh, so the edited node gets a copy of it (with the same vertex data).

/** The index accessor and mode a primitive was loaded with. */
function loadedTriangles(primitive) {
    return primitive.loadedTriangles ?? { indices: primitive.indices, mode: primitive.mode };
}

function ownMesh(gltf, node) {
    const mesh = gltf.meshes[node.mesh];
    if (mesh.ownerNode === node) {
        return mesh;
    }
    const primitives = mesh.primitives.map((primitive) =>
        Object.assign(Object.create(Object.getPrototypeOf(primitive)), primitive, {
            vertexArrays: undefined
        })
    );
    const index = gltf.meshes.length;
    const own = Object.create(mesh, {
        primitives: { value: primitives, enumerable: true },
        ownerNode: { value: node },
        gltfObjectIndex: { value: index, enumerable: true }
    });
    gltf.meshes.push(own);
    node.mesh = index;
    return own;
}

/**
 * @param {WebGL2RenderingContext} context
 * @param {glTF} gltf
 * @param {gltfNode} node with a mesh
 * @param {number} primitiveIndex
 * @param {Uint32Array} [triangles] vertex indices of the triangles to draw; undefined: as loaded
 */
function setTriangles(context, gltf, node, primitiveIndex, triangles) {
    const primitive = ownMesh(gltf, node).primitives[primitiveIndex];
    primitive.vertexArrays?.forEach(({ vertexArray }) => context.deleteVertexArray(vertexArray));
    primitive.vertexArrays = undefined; // they hold the index buffer
    primitive.loadedTriangles ??= loadedTriangles(primitive);
    const loaded = primitive.loadedTriangles; // edited: index of the accessor added for it
    if (loaded.edited !== undefined) {
        const previous = gltf.accessors[loaded.edited];
        context.deleteBuffer(previous.glBuffer ?? null);
        previous.glBuffer = undefined;
    }
    if (triangles === undefined) {
        primitive.indices = loaded.indices;
        primitive.mode = loaded.mode;
        return;
    }
    const accessor = Object.assign(new gltfAccessor(), {
        componentType: GL.UNSIGNED_INT,
        count: triangles.length,
        type: "SCALAR",
        typedView: triangles,
        filteredView: triangles
    });
    loaded.edited ??= gltf.accessors.length;
    gltf.accessors[loaded.edited] = accessor;
    primitive.indices = loaded.edited;
    primitive.mode = GL.TRIANGLES;
}

export { loadedTriangles, setTriangles };
