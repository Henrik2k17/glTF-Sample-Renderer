/**
 * kraken.worker.js (bundled to dist/libs, see rollup.config.js)
 *
 * Web Worker that decompresses the levels of a KTX2 texture (see ktx2_unpacker.js).
 *
 * Messages in:  { bytes: Uint8Array, levels: [{ offset, length, size, target }], byteLength }
 *               levels: offset and length in bytes, uncompressed size, offset in the output
 * Messages out: { unpacked: Uint8Array of byteLength bytes } or { error: string }
 */

import { oodleDecompress } from "@gmvjs/codecs/oodle";

self.onmessage = ({ data: { bytes, levels, byteLength } }) => {
    try {
        const unpacked = new Uint8Array(byteLength);
        for (const { offset, length, size, target } of levels) {
            unpacked.set(oodleDecompress(bytes.subarray(offset, offset + length), size), target);
        }
        self.postMessage({ unpacked }, [unpacked.buffer]);
    } catch (error) {
        self.postMessage({ error: error?.message ?? String(error) });
    }
};
