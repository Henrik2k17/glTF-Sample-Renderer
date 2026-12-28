// TIFF encoder, used by png.worker.js: MSFS packages have textures that must keep a .tif name.

/**
 * Encodes 8-bit RGBA pixels (row 0 first) as a deflate-compressed TIFF. The pixels are stored
 * exactly, with unassociated alpha unless every pixel is opaque.
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | Uint8ClampedArray} rgba
 * @param {number} channels 1 (greyscale: the red channel), 3 or 4
 * @returns {Promise<Blob>}
 */
async function encodeTiff(width, height, rgba, channels) {
    let samples = rgba;
    if (channels !== 4) {
        samples = new Uint8Array(width * height * channels);
        for (let i = 0; i < width * height; i++) {
            for (let c = 0; c < channels; c++) {
                samples[i * channels + c] = rgba[i * 4 + c];
            }
        }
    }
    const strip = await new Response(
        new Blob([samples]).stream().pipeThrough(new CompressionStream("deflate"))
    ).arrayBuffer();

    const Short = 3;
    const Long = 4;
    const entries = [
        [256, Long, [width]],
        [257, Long, [height]],
        [258, Short, Array(channels).fill(8)], // bits per sample
        [259, Short, [8]], // compression: deflate
        [262, Short, [channels === 1 ? 1 : 2]], // black is zero / RGB
        [273, Long, undefined], // strip offset, known below
        [277, Short, [channels]],
        [278, Long, [height]], // rows per strip
        [279, Long, [strip.byteLength]],
        [284, Short, [1]] // interleaved channels
    ];
    if (channels === 4) {
        entries.push([338, Short, [2]]); // extra sample: unassociated alpha
    }
    const directoryEnd = 8 + 2 + entries.length * 12 + 4;
    const headerLength = directoryEnd + 8; // room for the bits per sample
    entries.find(([tag]) => tag === 273)[2] = [headerLength];

    const header = new DataView(new ArrayBuffer(headerLength));
    header.setUint16(0, 0x4949); // little endian
    header.setUint16(2, 42, true);
    header.setUint32(4, 8, true);
    header.setUint16(8, entries.length, true);
    entries.forEach(([tag, type, values], index) => {
        const at = 10 + index * 12;
        header.setUint16(at, tag, true);
        header.setUint16(at + 2, type, true);
        header.setUint32(at + 4, values.length, true);
        if (type === Long) {
            header.setUint32(at + 8, values[0], true);
            return;
        }
        // up to two shorts fit into the entry
        let target = at + 8;
        if (values.length > 2) {
            header.setUint32(target, directoryEnd, true);
            target = directoryEnd;
        }
        values.forEach((value, i) => header.setUint16(target + i * 2, value, true));
    });
    return new Blob([header.buffer, strip], { type: "image/tiff" });
}

export { encodeTiff };
