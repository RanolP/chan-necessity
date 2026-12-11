// What song detection needs:
//   - the INT8 ONNX encoder from the RanolP/live-caught v0.6.0 release
//     (~1.4 MB), fetched here and kept in Cache Storage. GitHub release
//     downloads redirect to a host without CORS headers, so it goes through
//     GM_xmlhttpRequest (@connect hosts);
//   - the lcvt1 music DB and the artist names, which the worker reads
//     itself over CORS (Range requests, its own Cache Storage entries).
import { getLogger } from "../shared/logtape.ts";

const logger = getLogger(["live-caught", "assets"]);

export const MODEL_URL = "https://github.com/RanolP/live-caught/releases/download/v0.6.0/cqt_resnet_p_db_only_8s_v0.6.0_singing_uint8.onnx";
export const DB_BASE = "https://ranolp.github.io/live-caught/db/";
export const ARTISTS_URL = "https://raw.githubusercontent.com/RanolP/live-caught/v0.6.0/catalog/artists.jsonl";
export const WASM_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const CACHE = "chan-necessity-live-caught-v2";
const MODEL_TIMEOUT_MS = 120_000;

export interface Assets {
    model: ArrayBuffer;
    dbBase: string;
    artistsUrl: string;
}
export type AssetResult = { assets: Assets } | { error: string; modelMissing: boolean };
/** `loaded`/`total` in bytes of the file now downloading; total 0 if unknown. */
export type AssetProgress = (file: string, loaded: number, total: number) => void;

function gmGet(url: string, timeout: number, signal: AbortSignal, onProgress?: (loaded: number, total: number) => void): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
        const req = GM_xmlhttpRequest<ArrayBuffer>({
            url,
            method: "GET",
            responseType: "arraybuffer",
            timeout,
            onprogress: (r) => onProgress?.(r.loaded, r.total > 0 ? r.total : 0),
            onload: (r) => (r.status === 200 ? resolve(r.response) : reject(new Error(`${url} → HTTP ${r.status} ${String(r.statusText ?? "")}`))),
            onerror: (r) => reject(new Error(`${url} → network error ${r?.error ?? ""}`)),
            ontimeout: () => reject(new Error(`${url} → timeout`)),
        });
        signal.addEventListener("abort", () => {
            req.abort();
            reject(new DOMException("aborted", "AbortError"));
        }, { once: true });
    });
}
export async function loadAssets(onProgress: AssetProgress, signal: AbortSignal): Promise<AssetResult> {
    let cache: Cache | null = null;
    try {
        cache = await caches.open(CACHE);
    } catch (error) {
        logger.warn("cache storage unavailable, the model is fetched every load {error}", { error });
    }
    try {
        let model = await (await cache?.match(MODEL_URL))?.arrayBuffer();
        if (!model) {
            onProgress("모델", 0, 0);
            model = await gmGet(MODEL_URL, MODEL_TIMEOUT_MS, signal, (loaded, total) => onProgress("모델", loaded, total));
            await cache?.put(MODEL_URL, new Response(model.slice(0))).catch((error) => logger.warn("could not cache the model {error}", { error }));
        }
        return { assets: { model, dbBase: DB_BASE, artistsUrl: ARTISTS_URL } };
    } catch (error) {
        if (signal.aborted) throw error;
        logger.warn("model not available {error}", { error });
        return { error: `${MODEL_URL}: ${error instanceof Error ? error.message : String(error)}`, modelMissing: true };
    }
}
