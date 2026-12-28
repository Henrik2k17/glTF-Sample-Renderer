// The sim's own MSFS 2024 packages compress the mip levels of their KTX2 textures with Oodle
// Kraken. unpackKtx2 turns such a file into the plain KTX2 that other packages contain.

import { isKrakenKtx2 } from "./image_decoders.js";

const WorkerCount = 4; // as many images as gltfLoader.uploadDeferredImages decodes at once
const idleWorkers = [];
const waiting = []; // resolve functions of the calls waiting for a worker
let workerCount = 0;

async function acquireWorker() {
    if (idleWorkers.length > 0) {
        return idleWorkers.pop();
    }
    if (workerCount < WorkerCount) {
        const worker = new Worker(new URL("./libs/kraken.worker.js", import.meta.url), { type: "module" }); // relative to the rollup build
        workerCount++;
        return worker;
    }
    return await new Promise((resolve) => waiting.push(resolve));
}

function releaseWorker(worker) {
    const next = waiting.shift();
    if (next !== undefined) {
        next(worker);
    } else {
        idleWorkers.push(worker);
    }
}

async function runWorker(message, transfer) {
    const worker = await acquireWorker();
    try {
        return await new Promise((resolve, reject) => {
            worker.onmessage = ({ data }) =>
                data.error === undefined
                    ? resolve(data.unpacked)
                    : reject(new Error(`Kraken data could not be read: ${data.error}`));
            worker.onerror = (event) => {
                event.preventDefault();
                reject(new Error(`Kraken worker failed: ${event.message}`));
            };
            worker.postMessage(message, transfer);
        });
    } finally {
        releaseWorker(worker);
    }
}

/**
 * @param {Uint8Array} bytes a KTX2 file; it may end after the largest level needed
 * @returns {Promise<Uint8Array>} the same file without Kraken compression; bytes itself if it
 *   has none. Levels missing in bytes are missing at the end of the result, too.
 */
async function unpackKtx2(bytes) {
    if (!isKrakenKtx2(bytes)) {
        return bytes;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const levelCount = Math.max(1, view.getUint32(40, true));
    const entries = [];
    for (let level = 0; level < levelCount; level++) {
        const entry = 80 + level * 24;
        entries.push({
            entry,
            offset: Number(view.getBigUint64(entry, true)),
            length: Number(view.getBigUint64(entry + 8, true)),
            size: Number(view.getBigUint64(entry + 16, true))
        });
    }
    // Everything in front of the image data stays; the levels follow, smallest first as before.
    entries.sort((a, b) => a.offset - b.offset);
    const start = Math.min(entries[0].offset, bytes.byteLength);
    let end = start;
    for (const level of entries) {
        level.target = end;
        end += level.size;
    }
    const levels = entries.filter(({ offset, length }) => offset + length <= bytes.byteLength);
    const byteLength = levels.reduce((sum, { size }) => sum + size, start);
    const copy = bytes.slice();
    const unpacked = await runWorker({ bytes: copy, levels, byteLength }, [copy.buffer]);

    unpacked.set(bytes.subarray(0, start));
    const header = new DataView(unpacked.buffer);
    header.setUint32(44, 0, true); // supercompressionScheme: none
    for (const { entry, size, target } of entries) {
        header.setBigUint64(entry, BigInt(target), true);
        header.setBigUint64(entry + 8, BigInt(size), true);
    }
    return unpacked;
}

export { unpackKtx2 };
