// Overlays: the nodes of a second glTF below nodes of the shown one, without loading that again.
// Its objects go to the end of the arrays of the shown glTF, so all indices there stay valid.
// They stay in the arrays when the overlay is removed, but nothing draws them anymore.

const Arrays = [
    "buffers",
    "bufferViews",
    "accessors",
    "images",
    "samplers",
    "textures",
    "materials",
    "meshes",
    "nodes"
];

/**
 * @param {glTF} gltf the shown one
 * @param {glTF} overlay loaded with the same context; no skins, animations or morph targets
 * @param {number[]} parents for each node of the overlay's scene the node of gltf it goes below
 * @returns {number} what to add to the overlay's material indices
 */
function addOverlay(gltf, overlay, parents) {
    const offsets = Object.fromEntries(Arrays.map((name) => [name, gltf[name].length]));
    const shift = (object, key, array) => {
        if (object[key] !== undefined) {
            object[key] += offsets[array];
        }
    };
    overlay.bufferViews.forEach((view) => shift(view, "buffer", "buffers"));
    overlay.accessors.forEach((accessor) => shift(accessor, "bufferView", "bufferViews"));
    overlay.images.forEach((image) => shift(image, "bufferView", "bufferViews"));
    for (const texture of overlay.textures) {
        shift(texture, "source", "images");
        shift(texture, "sampler", "samplers");
    }
    for (const material of overlay.materials) {
        new Set(material.textures).forEach((info) => shift(info, "index", "textures"));
    }
    for (const primitive of overlay.meshes.flatMap((mesh) => mesh.primitives)) {
        shift(primitive, "indices", "accessors");
        shift(primitive, "material", "materials");
        Object.keys(primitive.attributes).forEach((name) =>
            shift(primitive.attributes, name, "accessors")
        );
        primitive.glAttributes.forEach((attribute) => shift(attribute, "accessor", "accessors"));
    }
    const roots = overlay.scenes[0].nodes.map((index) => index + offsets.nodes);
    for (const node of overlay.nodes) {
        shift(node, "mesh", "meshes");
        node.children = node.children.map((child) => child + offsets.nodes);
        node.isOverlay = true;
        node.translation = [...node.translation]; // marks it as changed: its place isn't calculated yet
    }
    for (const name of Arrays) {
        overlay[name].forEach((object, index) => {
            if (object.gltfObjectIndex !== undefined) {
                object.gltfObjectIndex = offsets[name] + index;
            }
            gltf[name].push(object);
        });
    }
    roots.forEach((root, index) => {
        const parent = gltf.nodes[parents[index]];
        parent.children = [...parent.children, root];
    });
    gltf.addNodeMetaInformation();
    return offsets.materials;
}

/** Takes an overlay out of the glTF; its GPU objects have to be freed then (gltfLoader.unload). */
function removeOverlay(gltf, overlay) {
    const own = new Set(overlay.nodes);
    for (const node of gltf.nodes) {
        if (!own.has(node) && node.children.some((child) => own.has(gltf.nodes[child]))) {
            node.children = node.children.filter((child) => !own.has(gltf.nodes[child]));
        }
    }
}

export { addOverlay, removeOverlay };
