// A glTF that is shown in place of another one with the same texture files, e.g. another LOD,
// uses the textures already on the GPU. They belong to the other one and have to be unloaded last.

const keyOf = (image) =>
    image.uri === undefined ? undefined : `${image.extras?.sourcePath}|${image.uri}`;

/**
 * @param {glTF} gltf loaded, but without its textures on the GPU
 * @param {glTF} owner has its textures on the GPU
 */
function shareTextures(gltf, owner) {
    const uploaded = new Map(); // key of the image -> owner's texture
    for (const texture of owner.textures) {
        const image = owner.images[texture.source];
        if (image?.image !== undefined && (texture.initialized || texture.initializedSRGB)) {
            uploaded.set(keyOf(image), texture);
        }
    }
    const infos = gltf.materials.flatMap((material) => material.textures ?? []);
    gltf.images.forEach((image, index) => {
        const source = keyOf(image) === undefined ? undefined : uploaded.get(keyOf(image));
        const hasVariant = ({ index: texture, linear }) =>
            gltf.textures[texture]?.source !== index ||
            (linear ? source.initialized : source.initializedSRGB);
        if (source === undefined || !infos.every(hasVariant)) {
            return;
        }
        const { image: content, mimeType } = owner.images[source.source];
        Object.assign(image, {
            image: content,
            mimeType,
            deferredSource: undefined,
            isShared: true
        });
        for (const texture of gltf.textures.filter((one) => one.source === index)) {
            const { glTexture, glTextureSRGB, initialized, initializedSRGB, mipLevelCount, type } =
                source;
            Object.assign(texture, {
                glTexture,
                glTextureSRGB,
                initialized,
                initializedSRGB,
                mipLevelCount,
                type,
                isShared: true
            });
        }
    });
}

export { shareTextures };
