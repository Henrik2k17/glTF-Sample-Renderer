import { vec3 } from "gl-matrix";
import { jsToGl } from "./utils.js";
import { gltfAccessor } from "./accessor.js";
import { GltfObject } from "./gltf_object.js";
import { isMsfsAsset, isMsfsInvisibleMaterial } from "./msfs.js";

function getSceneExtents(gltf, sceneIndex, outMin, outMax) {
    // MSFS helper geometry (e.g. a 150 m LOD bounding box) would dominate the framing.
    // Fall back to all geometry if the scene contains nothing else.
    computeSceneExtents(gltf, sceneIndex, outMin, outMax, true);
    if (outMin[0] === Number.POSITIVE_INFINITY) {
        computeSceneExtents(gltf, sceneIndex, outMin, outMax, false);
    }
}

function computeSceneExtents(gltf, sceneIndex, outMin, outMax, skipMsfsInvisible) {
    const boxes = getNodesBoxes(gltf, gltf.scenes[sceneIndex].nodes, skipMsfsInvisible);
    uniteBoxes(isMsfsAsset(gltf) ? withoutStrayBoxes(boxes) : boxes, outMin, outMax);
}

/**
 * Bounds of a node and its descendants, skipping MSFS helper geometry unless it is all there is.
 * Leaves outMin at +Infinity if the subtree has no geometry.
 */
function getNodeExtents(gltf, nodeIndex, outMin, outMax) {
    uniteBoxes(getNodesBoxes(gltf, [nodeIndex], true), outMin, outMax);
    if (outMin[0] === Number.POSITIVE_INFINITY) {
        uniteBoxes(getNodesBoxes(gltf, [nodeIndex], false), outMin, outMax);
    }
}

/**
 * Drops the few parts that lie far away from all others, e.g. misplaced cargo floor rollers 175 m
 * beside the PMDG 777F: at most 1% of the parts, beyond a gap as wide as everything else.
 * @param {{min: vec3, max: vec3}[]} boxes
 * @returns {{min: vec3, max: vec3}[]}
 */
function withoutStrayBoxes(boxes) {
    const maxStrays = Math.floor(boxes.length * 0.01);
    if (maxStrays === 0) {
        return boxes;
    }
    const centers = boxes.map(({ min, max }) => vec3.lerp(vec3.create(), min, max, 0.5));
    const median = [0, 1, 2].map(
        (i) => centers.map((center) => center[i]).sort((a, b) => a - b)[centers.length >> 1]
    );
    const parts = boxes.map((box, index) => {
        const distance = vec3.distance(centers[index], median);
        const radius = (box.max[0] - box.min[0]) / 2; // the boxes are cubes around spheres
        return { box, near: distance - radius, far: distance + radius };
    });
    parts.sort((a, b) => a.near - b.near);
    let reach = 0;
    for (const [index, part] of parts.entries()) {
        if (index >= parts.length - maxStrays && part.near > 2 * reach) {
            return parts.slice(0, index).map(({ box }) => box);
        }
        reach = Math.max(reach, part.far);
    }
    return boxes;
}

function uniteBoxes(boxes, outMin, outMax) {
    for (const i of [0, 1, 2]) {
        outMin[i] = Number.POSITIVE_INFINITY;
        outMax[i] = Number.NEGATIVE_INFINITY;
    }
    for (const { min, max } of boxes) {
        vec3.min(outMin, outMin, min);
        vec3.max(outMax, outMax, max);
    }
}

function getNodesBoxes(gltf, rootNodeIndices, skipMsfsInvisible) {
    const boxes = [];
    let nodeIndices = rootNodeIndices.slice();
    while (nodeIndices.length > 0) {
        const node = gltf.nodes[nodeIndices.pop()];
        nodeIndices = nodeIndices.concat(node.children);

        if (node.mesh === undefined) {
            continue;
        }

        const mesh = gltf.meshes[node.mesh];
        if (mesh.primitives === undefined) {
            continue;
        }

        for (const primitive of mesh.primitives) {
            if (skipMsfsInvisible && isMsfsInvisibleMaterial(gltf.materials[primitive.material])) {
                continue;
            }
            const attribute = primitive.glAttributes.find((a) => a.attribute == "POSITION");
            if (attribute === undefined) {
                continue;
            }

            const accessor = gltf.accessors[attribute.accessor];
            const assetMin = vec3.create();
            const assetMax = vec3.create();
            getExtentsFromAccessor(accessor, node.getRenderedWorldTransform(), assetMin, assetMax);
            boxes.push({ min: assetMin, max: assetMax });
        }
    }

    return boxes;
}

function getExtentsFromAccessor(accessor, worldTransform, outMin, outMax) {
    let min = jsToGl(accessor.min);
    let max = jsToGl(accessor.max);

    if (accessor.normalized) {
        min = gltfAccessor.dequantize(min, accessor.componentType);
        max = gltfAccessor.dequantize(max, accessor.componentType);
    }

    // Construct all eight corners from min and max values
    let boxVertices = [
        vec3.fromValues(min[0], min[1], min[2]),
        vec3.fromValues(min[0], min[1], max[2]),
        vec3.fromValues(min[0], max[1], min[2]),
        vec3.fromValues(min[0], max[1], max[2]),

        vec3.fromValues(max[0], min[1], min[2]),
        vec3.fromValues(max[0], min[1], max[2]),
        vec3.fromValues(max[0], max[1], min[2]),
        vec3.fromValues(max[0], max[1], max[2])
    ];

    // Transform all bounding box vertices
    for (let i in boxVertices) {
        vec3.transformMat4(boxVertices[i], boxVertices[i], worldTransform);
    }

    // Create new (axis-aligned) bounding box out of transformed bounding box
    const boxMin = vec3.clone(boxVertices[0]); // initialize
    const boxMax = vec3.clone(boxVertices[0]);

    for (let i in boxVertices) {
        for (const component of [0, 1, 2]) {
            boxMin[component] = Math.min(boxMin[component], boxVertices[i][component]);
            boxMax[component] = Math.max(boxMax[component], boxVertices[i][component]);
        }
    }

    const center = vec3.create();
    vec3.add(center, boxMax, boxMin);
    vec3.scale(center, center, 0.5);

    const centerToSurface = vec3.create();
    vec3.sub(centerToSurface, boxMax, center);

    const radius = vec3.length(centerToSurface);

    for (const i of [0, 1, 2]) {
        outMin[i] = center[i] - radius;
        outMax[i] = center[i] + radius;
    }
}

function getAnimatedIndices(gltf, prefix, properties) {
    const checkNodePointer = (pointer, prefix, properties, graphNode = undefined) => {
        if (!pointer.startsWith(prefix)) {
            return undefined;
        }
        let match = undefined;
        for (const property of properties) {
            if (pointer.endsWith("/" + property)) {
                match = property;
                break;
            }
        }
        if (!match) {
            return undefined;
        }
        const indexPart = pointer.substring(prefix.length, pointer.length - ("/" + match).length);
        if (indexPart.startsWith("{") && indexPart.endsWith("}")) {
            // Check in interactivity graph
            if (graphNode === undefined) {
                return undefined;
            }
            const nodeId = indexPart.substring(1, indexPart.length - 1);
            if (graphNode.values[nodeId] !== undefined) {
                return parseInt(graphNode.values[nodeId]);
            }
            // Every node can be animated since it is determined at runtime
            return Infinity;
        }
        return parseInt(indexPart);
    };

    const animatedIndices = new Set();
    let runtimeChanges = false;

    // Check animation channels
    for (const animation of gltf.animations) {
        for (const channel of animation.channels) {
            const target = channel.target;
            if (
                prefix === "/nodes/" &&
                target.node !== undefined &&
                properties.includes(target.path)
            ) {
                animatedIndices.add(target.node);
            }
            const pointer = target.extensions?.KHR_animation_pointer?.pointer;
            if (pointer) {
                const result = checkNodePointer(pointer, prefix, properties);
                if (result !== undefined) {
                    animatedIndices.add(result);
                }
            }
        }
    }

    // Check interactivity graphs
    if (gltf.extensions?.KHR_interactivity?.graphs !== undefined) {
        for (const graph of gltf.extensions.KHR_interactivity.graphs) {
            let pointerSetID = undefined;
            for (const [index, declaration] of graph.declarations.entries()) {
                if (declaration.op === "pointer/set") {
                    pointerSetID = index;
                    break;
                }
            }
            if (pointerSetID === undefined) {
                continue;
            }
            for (const node of graph.nodes) {
                if (node.declaration !== pointerSetID) {
                    continue;
                }
                const pointer = node.configuration.pointer.value[0];
                const result = checkNodePointer(pointer, prefix, properties, node);
                if (result === Infinity) {
                    runtimeChanges = true;
                } else if (result !== undefined) {
                    animatedIndices.add(result);
                }
            }
        }
    }
    return { animatedIndices: animatedIndices, runtimeChanges: runtimeChanges };
}

function getMorphedNodeIndices(gltf) {
    const morphedNodes = new Set();
    const morphedMeshes = new Set();
    for (const mesh of gltf.meshes) {
        if (mesh.primitives === undefined) {
            continue;
        }
        for (const primitive of mesh.primitives) {
            let isMorphed = false;
            if (primitive.targets !== undefined && primitive.targets.length > 0) {
                for (const target of primitive.targets) {
                    if (target.POSITION !== undefined) {
                        isMorphed = true;
                        break;
                    }
                }
            }
            if (isMorphed) {
                morphedMeshes.add(mesh.gltfObjectIndex);
                break;
            }
        }
    }
    for (const node of gltf.nodes) {
        if (node.mesh !== undefined && morphedMeshes.has(node.mesh)) {
            morphedNodes.add(node.gltfObjectIndex);
        }
    }
    return morphedNodes;
}

function recurseAllAnimatedProperties(gltfObject, callable, currentPath = "") {
    if (gltfObject === undefined || !(gltfObject instanceof GltfObject)) {
        return;
    }

    // Call for all animated properties of this gltfObject
    for (const property of gltfObject.constructor.animatedProperties) {
        if (gltfObject[property] === undefined) {
            continue;
        }
        callable(currentPath, property, gltfObject, false);
    }

    // Call for all read-only animated properties of this gltfObject
    for (const property of gltfObject.constructor.readOnlyAnimatedProperties) {
        if (gltfObject[property] === undefined) {
            continue;
        }
        callable(currentPath, property, gltfObject, true);
    }

    // Recurse into all GltfObject
    for (const key in gltfObject) {
        if (gltfObject[key] instanceof GltfObject) {
            recurseAllAnimatedProperties(gltfObject[key], callable, currentPath + "/" + key);
        } else if (Array.isArray(gltfObject[key])) {
            if (gltfObject[key].length === 0 || !(gltfObject[key][0] instanceof GltfObject)) {
                continue;
            }
            for (let i = 0; i < gltfObject[key].length; i++) {
                recurseAllAnimatedProperties(
                    gltfObject[key][i],
                    callable,
                    currentPath + "/" + key + "/" + i
                );
            }
        }
    }

    // Recurse into all extensions
    for (const extensionName in gltfObject.extensions) {
        const extension = gltfObject.extensions[extensionName];
        if (extension instanceof GltfObject) {
            recurseAllAnimatedProperties(
                extension,
                callable,
                currentPath + "/extensions/" + extensionName
            );
        }
    }
}

export {
    getSceneExtents,
    getNodeExtents,
    getAnimatedIndices,
    getMorphedNodeIndices,
    recurseAllAnimatedProperties
};
