import {
    decodeBlockCompressedKtx2,
    isBlockCompressedKtx2,
    readKtx2KeyValues
} from "../ResourceLoader/image_decoders.js";
import { unpackKtx2 } from "../ResourceLoader/ktx2_unpacker.js";

/**
 * Turns textures compiled by the MSFS 2024 package builder (KTX2) back into source images. The
 * GPU decodes them (see TextureReader.readCompiled), workers encode the images. dispose() it
 * when done.
 */
class CompiledTextureExporter {
    /**
     * @param {TextureReader} textureReader
     * @param {number} workerCount how many textures can be exported at the same time
     */
    constructor(textureReader, workerCount) {
        this.textureReader = textureReader;
        this.workers = Array.from(
            { length: workerCount },
            () => new Worker(new URL("./libs/png.worker.js", import.meta.url), { type: "module" }) // relative to the rollup build
        );
        this.idleWorkers = [...this.workers];
    }

    /**
     * At most workerCount calls may be pending.
     * @param {Uint8Array} bytes a KTX2 file
     * @param {"png" | "tiff"} [format]
     * @returns {Promise<{image: Blob, flags: string[], hasTransparency: boolean, hasAlpha: boolean}>}
     *   flags: the builder's bitmap flags, empty if the file has none; hasTransparency: whether
     *   the builder kept an alpha channel; hasAlpha: whether the image has one
     */
    async export(bytes, format = "png") {
        bytes = await unpackKtx2(bytes);
        if (!isBlockCompressedKtx2(bytes)) {
            throw new Error("not a KTX2 file with plain block-compressed data");
        }
        const metadata = readKtx2KeyValues(bytes);
        const flags = new TextDecoder()
            .decode(metadata.get("ASOBO_flags") ?? new Uint8Array(0))
            .split("\0")
            .filter((flag) => flag !== "");
        const image = decodeBlockCompressedKtx2(bytes);
        const pixels = this.textureReader.readCompiled(
            image,
            flags.includes("METAL_ROUGH_AO_DATA") || flags.includes("AO_DATA")
        );
        // The builder compiles greyscale images to BC4, whatever their slot.
        const grey = image.compressed.format.startsWith("BC4");
        const { width, height } = image;
        const encoded = await this.encode({ width, height, pixels, grey, format });
        return { image: encoded.image, flags, hasTransparency: metadata.get("ASOBO_transp")?.[0] === 1, hasAlpha: encoded.hasAlpha };
    }

    encode(message) {
        const worker = this.idleWorkers.pop();
        return new Promise((resolve, reject) => {
            worker.onmessage = ({ data }) => {
                this.idleWorkers.push(worker);
                if (data.error === undefined) {
                    resolve(data);
                } else {
                    reject(new Error(data.error));
                }
            };
            worker.onerror = (event) => {
                event.preventDefault();
                this.idleWorkers.push(worker);
                reject(new Error(`PNG worker failed: ${event.message}`));
            };
            worker.postMessage(message, [message.pixels.buffer]);
        });
    }

    dispose() {
        this.workers.forEach((worker) => worker.terminate());
    }
}

export { CompiledTextureExporter };
