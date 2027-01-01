import { mat4 } from "gl-matrix";

// What lies in a box drawn in the view, see GltfView.readViewBox.

const MaxSlope = 20; // of a face seen from the side: how much its distance changes per pixel

// Places in a face that are looked up, as weights of its corners: a face can be partly covered
const Samples = [
    [1 / 3, 1 / 3, 1 / 3],
    [0.8, 0.1, 0.1],
    [0.1, 0.8, 0.1],
    [0.1, 0.1, 0.8]
];

const corners = new Float64Array(9); // see ViewBox.isVisible

class ViewBox {
    /**
     * @param {object} gltf
     * @param {object} region
     * @param {number} region.width in pixels
     * @param {number} region.height
     * @param {number} region.viewHeight of the whole view
     * @param {number[]} region.bounds [minX, minY, maxX, maxY] in normalized device coordinates
     * @param {mat4} region.view
     * @param {mat4} region.projection
     * @param {mat4} region.viewProjection
     * @param {Float32Array} [region.distances] see Renderer.readViewDistances; without them,
     *   hidden faces count as visible
     */
    constructor(gltf, region) {
        this.gltf = gltf;
        this.region = region;
    }

    /** From where a primitive's faces are seen: 1: front, -1: front of a mirrored node, 0: both. */
    facingOf(node, primitive) {
        if (this.gltf.materials[primitive.material]?.doubleSided) {
            return 0;
        }
        return mat4.determinant(node.getRenderedWorldTransform()) < 0 ? -1 : 1;
    }

    /**
     * Which faces are completely in the box.
     * @param {Uint32Array} triangles
     * @param {Float32Array} positions in world space
     * @returns {number[]} triangle numbers
     */
    facesInside(triangles, positions) {
        const { viewProjection: m, bounds } = this.region;
        const isInside = new Uint8Array(positions.length / 3);
        let any = false;
        for (let i = 0; i < isInside.length; i++) {
            const x = positions[i * 3];
            const y = positions[i * 3 + 1];
            const z = positions[i * 3 + 2];
            const w = m[3] * x + m[7] * y + m[11] * z + m[15];
            const clipX = m[0] * x + m[4] * y + m[8] * z + m[12];
            const clipY = m[1] * x + m[5] * y + m[9] * z + m[13];
            if (
                w > 0 &&
                clipX >= bounds[0] * w &&
                clipX <= bounds[2] * w &&
                clipY >= bounds[1] * w &&
                clipY <= bounds[3] * w
            ) {
                isInside[i] = 1;
                any = true;
            }
        }
        const faces = [];
        for (let i = 0; any && i < triangles.length; i += 3) {
            if (
                isInside[triangles[i]] &&
                isInside[triangles[i + 1]] &&
                isInside[triangles[i + 2]]
            ) {
                faces.push(i / 3);
            }
        }
        return faces;
    }

    /**
     * Whether a face in the box can be seen: compares it with the distances of what is drawn.
     * @param {Uint32Array} triangles
     * @param {Float32Array} positions in world space
     * @param {number} facing see facingOf
     */
    isVisible(face, triangles, positions, facing) {
        const { distances, view, projection, bounds, width, height, viewHeight } = this.region;
        if (distances === undefined) {
            return true;
        }
        // Called for millions of faces, so without vectors and matrices as objects.
        // Corners in view space: the camera is at 0 and looks along -z
        for (let k = 0; k < 3; k++) {
            const vertex = triangles[face * 3 + k] * 3;
            const x = positions[vertex];
            const y = positions[vertex + 1];
            const z = positions[vertex + 2];
            for (let axis = 0; axis < 3; axis++) {
                corners[k * 3 + axis] =
                    view[axis] * x + view[axis + 4] * y + view[axis + 8] * z + view[axis + 12];
            }
        }
        const [ax, ay, az, bx, by, bz, cx, cy, cz] = corners;
        const nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        const nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        const isOrthographic = projection[11] === 0;
        const cosine = isOrthographic
            ? nz / Math.hypot(nx, ny, nz)
            : -(nx * ax + ny * ay + nz * az) / (Math.hypot(nx, ny, nz) * Math.hypot(ax, ay, az));
        if (!(facing * cosine >= 0)) {
            return false; // also without an area
        }
        const slope = Math.min(MaxSlope, 1 / Math.max(Math.abs(cosine), 1e-6));
        for (const [wa, wb, wc] of Samples) {
            const x = ax * wa + bx * wb + cx * wc;
            const y = ay * wa + by * wb + cy * wc;
            const z = az * wa + bz * wb + cz * wc;
            const w = isOrthographic ? 1 : -z;
            const ndcX = (projection[0] * x + projection[8] * z + projection[12]) / w;
            const ndcY = (projection[5] * y + projection[9] * z + projection[13]) / w;
            const column = Math.floor(((ndcX - bounds[0]) / (bounds[2] - bounds[0])) * width);
            const row = Math.floor(((ndcY - bounds[1]) / (bounds[3] - bounds[1])) * height);
            const drawn =
                distances[Math.min(row, height - 1) * width + Math.min(column, width - 1)];
            const pixelSize = (2 * w) / (projection[5] * viewHeight);
            if (-z <= drawn + 2 * pixelSize * slope) {
                return true;
            }
        }
        return false;
    }
}

export { ViewBox };
