/**
 * png.worker.js
 *
 * Web Worker that encodes RGBA pixels as PNG or TIFF (see png_encoder.js, tiff_encoder.js).
 *
 * Messages in:  { width, height, pixels: Uint8ClampedArray, grey: boolean,
 *                 format: "png" | "tiff" }
 * Messages out: { image: Blob, hasAlpha: boolean } or { error: string }
 */

import { encodePng, isOpaque } from "./png_encoder.js";
import { encodeTiff } from "./tiff_encoder.js";

self.onmessage = async ({ data: { width, height, pixels, grey, format } }) => {
    try {
        const hasAlpha = !grey && !isOpaque(pixels);
        const image =
            format === "tiff"
                ? await encodeTiff(width, height, pixels, grey ? 1 : hasAlpha ? 4 : 3)
                : await encodePng(width, height, pixels, grey);
        self.postMessage({ image, hasAlpha });
    } catch (error) {
        self.postMessage({ error: error?.message ?? String(error) });
    }
};
