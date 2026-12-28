// PNG encoder, used by the GLB exports and by png.worker.js.

const CrcTable = (() => {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) {
            c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        }
        table[n] = c >>> 0;
    }
    return table;
})();

function crc32(bytes) {
    let crc = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) {
        crc = CrcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
    }
    return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
    const chunk = new Uint8Array(12 + data.length);
    const view = new DataView(chunk.buffer);
    view.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) {
        chunk[4 + i] = type.charCodeAt(i);
    }
    chunk.set(data, 8);
    view.setUint32(8 + data.length, crc32(chunk.subarray(4, 8 + data.length)));
    return chunk;
}

/** Whether all pixels have alpha 255. */
function isOpaque(rgba) {
    for (let i = 3; i < rgba.length; i += 4) {
        if (rgba[i] !== 255) {
            return false;
        }
    }
    return true;
}

/**
 * Encodes 8-bit RGBA pixels (row 0 first) as PNG, RGB when every pixel is opaque. The pixels
 * are stored exactly; a canvas would premultiply alpha and lose the colour of transparent texels.
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | Uint8ClampedArray} rgba
 * @param {boolean} [grey] store only the red channel, as a greyscale image
 * @returns {Promise<Blob>}
 */
async function encodePng(width, height, rgba, grey = false) {
    const channels = grey ? 1 : isOpaque(rgba) ? 3 : 4;
    const rowLength = width * channels;
    // filter type 1 (Sub) on every row: each byte minus the same channel of the pixel before
    const filtered = new Uint8Array(height * (rowLength + 1));
    for (let y = 0; y < height; y++) {
        const out = y * (rowLength + 1);
        filtered[out] = 1;
        for (let x = 0; x < width; x++) {
            for (let c = 0; c < channels; c++) {
                const i = (y * width + x) * 4 + c;
                const left = x > 0 ? rgba[i - 4] : 0;
                filtered[out + 1 + x * channels + c] = rgba[i] - left;
            }
        }
    }
    // "deflate" is the zlib format PNG's IDAT chunk uses
    const compressed = new Uint8Array(
        await new Response(
            new Blob([filtered]).stream().pipeThrough(new CompressionStream("deflate"))
        ).arrayBuffer()
    );
    const header = new Uint8Array(13);
    const headerView = new DataView(header.buffer);
    headerView.setUint32(0, width);
    headerView.setUint32(4, height);
    header[8] = 8; // bit depth
    header[9] = { 1: 0, 3: 2, 4: 6 }[channels]; // greyscale, RGB, RGBA
    const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    return new Blob(
        [
            signature,
            pngChunk("IHDR", header),
            pngChunk("IDAT", compressed),
            pngChunk("IEND", new Uint8Array(0))
        ],
        { type: "image/png" }
    );
}

export { encodePng, isOpaque };
