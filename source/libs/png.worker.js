/**
 * png.worker.js
 *
 * Web Worker that encodes RGBA pixels as PNG (see png_encoder.js).
 *
 * Messages in:  { width, height, pixels: Uint8ClampedArray, grey: boolean }
 * Messages out: { png: Blob, hasAlpha: boolean } or { error: string }
 */

import { encodePng, isOpaque } from "./png_encoder.js";

self.onmessage = async ({ data: { width, height, pixels, grey } }) => {
    try {
        const png = await encodePng(width, height, pixels, grey);
        self.postMessage({ png, hasAlpha: !grey && !isOpaque(pixels) });
    } catch (error) {
        self.postMessage({ error: error?.message ?? String(error) });
    }
};
