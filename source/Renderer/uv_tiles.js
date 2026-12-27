// UV tiles (UDIMs) for the Painter export. In a project with UV tiles Painter refuses meshes with
// a triangle that crosses a tile border or lies outside the tiles it knows. Materials that repeat
// their texture do both, so their triangles are cut at the borders and moved into one tile, where
// they show the same part of the texture.

/** UVs may miss the border by this much (rounding) without the triangle being cut. */
const Tolerance = 1 / 2048;

/** Tiles a single triangle may cover. Beyond this (stretched or broken UVs) it isn't cut. */
const MaxTilesPerTriangle = 4096;

/** @returns {[number, number]} column and row of a UDIM number (1001: 0, 0; 1012: 1, 1). */
function udimToTile(udim) {
    return [(udim - 1001) % 10, Math.floor((udim - 1001) / 10)];
}

/** The unit interval [n, n + 1] all values lie in, undefined if there is none. */
function commonUnit(values) {
    const start = Math.floor(Math.min(...values) + Tolerance);
    return Math.max(...values) <= start + 1 + Tolerance ? start : undefined;
}

/** The part of a convex polygon where sign * (component - border) >= 0. */
function clip(polygon, component, border, sign) {
    const result = [];
    for (let i = 0; i < polygon.length; i++) {
        const a = polygon[i];
        const b = polygon[(i + 1) % polygon.length];
        const da = sign * (a[component] - border);
        const db = sign * (b[component] - border);
        if (da >= 0) {
            result.push(a);
        }
        if ((da > 0 && db < 0) || (da < 0 && db > 0)) {
            const t = da / (da - db);
            const cut = a.map((value, k) => value + (b[k] - value) * t);
            cut[component] = border;
            result.push(cut);
        }
    }
    return result;
}

/**
 * Moves triangles into one UV tile, cutting those that cross a tile border.
 *
 * @param {object} mesh
 * @param {number[] | Uint32Array} mesh.indices triangle list
 * @param {Object<string, {data: Float32Array, components: number}>} mesh.attributes with TEXCOORD_0
 *   (v pointing down as in glTF); NORMAL and TANGENT directions are normalized after interpolation
 * @param {[number, number]} tile column and row of the target tile
 * @param {[boolean, boolean]} clamped whether the texture is clamped instead of repeated in u, v
 * @returns {{indices: Uint32Array, attributes: Object<string, Float32Array>, uncut: number}}
 *   uncut: triangles over more tiles than can be cut, their UVs are clamped to one tile
 */
function moveToUVTile({ indices, attributes }, [column, row], clamped = [false, false]) {
    const names = Object.keys(attributes);
    const offsets = {};
    let stride = 0;
    for (const name of names) {
        offsets[name] = stride;
        stride += attributes[name].components;
    }
    const uv = attributes.TEXCOORD_0.data;
    const uvOffset = offsets.TEXCOORD_0;
    const target = [column, -row]; // Painter's v points up: v' = 1 - v

    const output = Object.fromEntries(names.map((name) => [name, []]));
    const outIndices = [];
    const written = new Map(); // "vertex:unit u:unit v" -> new index, for vertices kept as they are
    let count = 0;
    let uncut = 0;

    const inTile = (value, unit, axis) => {
        const local = clamped[axis] ? value : value - unit;
        return Math.min(Math.max(local, 0), 1) + target[axis];
    };
    const writeOriginal = (vertex, units) => {
        const key = `${vertex}:${units[0]}:${units[1]}`;
        let index = written.get(key);
        if (index === undefined) {
            index = count++;
            written.set(key, index);
            for (const name of names) {
                const { data, components } = attributes[name];
                for (let k = 0; k < components; k++) {
                    const value = data[vertex * components + k];
                    output[name].push(name === "TEXCOORD_0" ? inTile(value, units[k], k) : value);
                }
            }
        }
        return index;
    };
    const writeCut = (vertex, units) => {
        for (const name of names) {
            const { components } = attributes[name];
            const values = vertex.slice(offsets[name], offsets[name] + components);
            if (name === "TEXCOORD_0") {
                values[0] = inTile(values[0], units[0], 0);
                values[1] = inTile(values[1], units[1], 1);
            } else if (name === "NORMAL" || name === "TANGENT") {
                const length = Math.hypot(values[0], values[1], values[2]) || 1;
                for (let k = 0; k < 3; k++) {
                    values[k] /= length;
                }
            }
            for (const value of values) {
                output[name].push(value);
            }
        }
        return count++;
    };

    /** Start of the units the values lie in; a clamped texture only changes at 0 and 1. */
    const unitStarts = (values, axis) => {
        const first = Math.floor(Math.min(...values) + Tolerance);
        const last = Math.ceil(Math.max(...values) - Tolerance) - 1;
        const starts = [];
        if (clamped[axis]) {
            for (const start of [-1, 0, 1]) {
                if ((start >= first || start === 1) && (start <= last || start === -1)) {
                    starts.push(start);
                }
            }
            return starts;
        }
        for (let start = first; start <= Math.max(first, last); start++) {
            starts.push(start);
        }
        return starts;
    };

    for (let i = 0; i + 2 < indices.length; i += 3) {
        const triangle = [indices[i], indices[i + 1], indices[i + 2]];
        const u = triangle.map((vertex) => uv[vertex * 2]);
        const v = triangle.map((vertex) => uv[vertex * 2 + 1]);
        const units = [commonUnit(u), commonUnit(v)];
        if (units[0] !== undefined && units[1] !== undefined) {
            triangle.forEach((vertex) => outIndices.push(writeOriginal(vertex, units)));
            continue;
        }
        const tiles = (Math.max(...u) - Math.min(...u) + 1) * (Math.max(...v) - Math.min(...v) + 1);
        if (!(tiles <= MaxTilesPerTriangle)) {
            uncut++;
            const middle = [u, v].map(
                (axis) => Math.floor((Math.min(...axis) + Math.max(...axis)) / 2) || 0
            );
            triangle.forEach((vertex) => outIndices.push(writeOriginal(vertex, middle)));
            continue;
        }
        const corners = triangle.map((vertex) =>
            names.flatMap((name) => {
                const { data, components } = attributes[name];
                return Array.from(data.subarray(vertex * components, (vertex + 1) * components));
            })
        );
        const cutToUnit = (polygon, axis, start) => {
            const component = uvOffset + axis;
            const open = clamped[axis]; // the outer parts of a clamped texture have no end
            const above = open && start < 0 ? polygon : clip(polygon, component, start, 1);
            return open && start > 0 ? above : clip(above, component, start + 1, -1);
        };
        for (const startU of unitStarts(u, 0)) {
            const strip = cutToUnit(corners, 0, startU);
            if (strip.length < 3) {
                continue;
            }
            for (const startV of unitStarts(
                strip.map((vertex) => vertex[uvOffset + 1]),
                1
            )) {
                const polygon = cutToUnit(strip, 1, startV);
                if (polygon.length < 3) {
                    continue;
                }
                const fan = polygon.map((vertex) => writeCut(vertex, [startU, startV]));
                for (let k = 1; k + 1 < fan.length; k++) {
                    outIndices.push(fan[0], fan[k], fan[k + 1]);
                }
            }
        }
    }
    return {
        indices: Uint32Array.from(outIndices),
        attributes: Object.fromEntries(
            names.map((name) => [name, Float32Array.from(output[name])])
        ),
        uncut
    };
}

/** Triangle list of a primitive (mode 4: triangles, 5: strip, 6: fan). */
function triangleList(indices, mode) {
    if (mode === 4) {
        return indices;
    }
    const list = [];
    for (let i = 0; i + 2 < indices.length; i++) {
        if (mode === 6) {
            list.push(indices[0], indices[i + 1], indices[i + 2]);
        } else {
            const odd = i % 2;
            list.push(indices[i], indices[i + 1 + odd], indices[i + 2 - odd]);
        }
    }
    return list;
}

export { moveToUVTile, triangleList, udimToTile };
