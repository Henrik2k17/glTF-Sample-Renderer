import { GL } from "./webgl.js";

// Puts the vertices and indices of many primitives into a few shared buffers. An aircraft has
// thousands of small primitives: with buffers of their own, the browser spends about a third of
// a frame on switching between them.

/** Vertices in a page, if it has more than one primitive. Aircraft have up to 100 bytes per vertex. */
const MaxPageVertices = 1 << 20;

const ComponentSizes = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };

/** Size of a tightly packed vertex attribute in bytes; undefined: it can't be copied as it is. */
function elementSize(gltf, accessor) {
    const size = ComponentSizes[accessor.componentType] * accessor.getComponentCount(accessor.type);
    const stride = accessor.byteStride(gltf);
    return size % 4 === 0 && (stride === 0 || stride === size) ? size : undefined;
}

/**
 * How the vertices of a primitive are stored: only primitives with the same layout can share
 * buffers. undefined: the primitive needs its own, e.g. because its shader uses the vertex number.
 */
function layoutOf(gltf, primitive) {
    if (
        primitive.skip ||
        primitive.mode !== GL.TRIANGLES ||
        primitive.indices === undefined ||
        primitive.targets.length > 0 ||
        primitive.glAttributes.length === 0 ||
        primitive.extensions?.KHR_gaussian_splatting !== undefined
    ) {
        return undefined;
    }
    const indices = gltf.accessors[primitive.indices];
    const indexStride = indices.byteStride(gltf);
    if (indexStride !== 0 && indexStride !== ComponentSizes[indices.componentType]) {
        return undefined;
    }
    const parts = [];
    const vertexCount = gltf.accessors[primitive.glAttributes[0].accessor].count;
    for (const { attribute, name, accessor: index } of primitive.glAttributes) {
        const accessor = gltf.accessors[index];
        if (accessor.count !== vertexCount || elementSize(gltf, accessor) === undefined) {
            return undefined;
        }
        parts.push(attribute, name, accessor.type, accessor.componentType, accessor.normalized);
    }
    return parts.join();
}

/** Copies indices for vertices that start at firstVertex; false if one of them isn't a vertex. */
function copyIndices(indices, target, offset, firstVertex, vertexCount) {
    const restart =
        indices.BYTES_PER_ELEMENT === 2 ? 0xffff : indices.BYTES_PER_ELEMENT === 1 ? 0xff : -1;
    for (let i = 0; i < indices.length; i++) {
        const index = indices[i];
        if (index >= vertexCount || index === restart) {
            return false;
        }
        target[offset + i] = index + firstVertex;
    }
    return true;
}

class SharedGeometry {
    /**
     * Uploads the primitives that can share buffers and sets their sharedRange: { page, indices,
     * offset }, with the offset of their indices in the page's index buffer in bytes. indices:
     * the accessor these are from; the range is out of date once the primitive has another one.
     * @param {WebGL2RenderingContext} context
     * @param {glTF} gltf
     * @param {gltfPrimitive[]} primitives
     */
    constructor(context, gltf, primitives) {
        this.context = context;
        /** { buffer, indexBuffer, attributes, vertexArrays: shader -> vertex array } */
        this.pages = [];

        const layouts = new Map();
        for (const primitive of primitives) {
            const layout = layoutOf(gltf, primitive);
            if (layout !== undefined) {
                if (!layouts.has(layout)) {
                    layouts.set(layout, []);
                }
                layouts.get(layout).push(primitive);
            }
        }
        for (const members of layouts.values()) {
            // Primitives with the same material are drawn together
            members.sort((a, b) => a.material - b.material);
            this.addPages(gltf, members);
        }
    }

    addPages(gltf, primitives) {
        let parts = new Map(); // vertices of the page: accessors -> { primitives, first, count }
        let vertexCount = 0;
        for (const primitive of primitives) {
            const key = primitive.glAttributes.map(({ accessor }) => accessor).join();
            let part = parts.get(key);
            if (part === undefined) {
                const { count } = gltf.accessors[primitive.glAttributes[0].accessor];
                if (vertexCount > 0 && vertexCount + count > MaxPageVertices) {
                    this.addPage(gltf, [...parts.values()], vertexCount);
                    parts = new Map();
                    vertexCount = 0;
                }
                part = { primitives: [], first: vertexCount, count };
                parts.set(key, part);
                vertexCount += count;
            }
            part.primitives.push(primitive);
        }
        this.addPage(gltf, [...parts.values()], vertexCount);
    }

    addPage(gltf, parts, vertexCount) {
        const attributes = [];
        let byteLength = 0;
        for (const { attribute, name, accessor: index } of parts[0].primitives[0].glAttributes) {
            const accessor = gltf.accessors[index];
            const size = elementSize(gltf, accessor);
            attributes.push({ attribute, name, accessor, size, offset: byteLength });
            byteLength += size * vertexCount;
        }
        const page = { attributes, vertexArrays: new Map() };

        const vertices = new Uint8Array(byteLength);
        for (const { primitives, first, count } of parts) {
            primitives[0].glAttributes.forEach(({ accessor }, i) => {
                const view = gltf.accessors[accessor].getTypedView(gltf);
                const { size, offset } = attributes[i];
                const bytes = new Uint8Array(
                    view.buffer,
                    view.byteOffset,
                    Math.min(view.byteLength, count * size)
                );
                vertices.set(bytes, offset + first * size);
            });
        }

        const members = parts.flatMap(({ primitives, first, count }) =>
            primitives.map((primitive) => ({
                primitive,
                first,
                count,
                indices: gltf.accessors[primitive.indices].getTypedView(gltf)
            }))
        );
        const indices = new Uint32Array(
            members.reduce((sum, member) => sum + member.indices.length, 0)
        );
        let used = 0;
        for (const { primitive, first, count, indices: own } of members) {
            if (copyIndices(own, indices, used, first, count)) {
                primitive.sharedRange = { page, indices: primitive.indices, offset: used * 4 };
                used += own.length;
            }
        }

        const gl = this.context;
        gl.bindVertexArray(null); // it would get the index buffer
        page.buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, page.buffer);
        gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        page.indexBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, page.indexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices.subarray(0, used), gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
        this.pages.push(page);
    }

    destroy() {
        for (const { buffer, indexBuffer, vertexArrays } of this.pages) {
            vertexArrays.forEach(({ vertexArray }) => this.context.deleteVertexArray(vertexArray));
            this.context.deleteBuffer(buffer);
            this.context.deleteBuffer(indexBuffer);
        }
        this.pages = [];
    }
}

export { SharedGeometry };
