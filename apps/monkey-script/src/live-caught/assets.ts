// What song detection needs:
//   - the INT8 ONNX encoder from the RanolP/live-caught v0.7.2 release (the fp16 file for a VOD on WebGPU)
//     (~1.4 MB), fetched here and kept in Cache Storage. GitHub release
//     downloads redirect to a host without CORS headers, so it goes through
//     GM_xmlhttpRequest (@connect hosts);
//   - the lcvt1 music DB and the artist names, which the worker reads
//     itself over CORS (Range requests, its own Cache Storage entries).
import { getLogger } from "../shared/logtape.ts";

const logger = getLogger(["live-caught", "assets"]);

const RELEASE = "https://github.com/RanolP/live-caught/releases/download/v0.7.2/";
/** What the wasm lanes run (live, and a VOD without WebGPU). */
export const MODEL_URL = RELEASE + "cqt_resnet_p_db_only_8s_v0.7.2_singing_uint8.onnx";
/** What the VOD's GPU encoder runs (dynamic batch). */
export const GPU_MODEL_URL = RELEASE + "cqt_resnet_p_db_only_8s_v0.7.2_singing_fp16.onnx";
export const DB_BASE = "https://ranolp.github.io/live-caught/db/";
export const ARTISTS_URL = "https://raw.githubusercontent.com/RanolP/live-caught/v0.7.2/catalog/artists.jsonl";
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
export async function loadAssets(onProgress: AssetProgress, signal: AbortSignal, gpu = false): Promise<AssetResult> {
    const MODEL_URL_ = gpu ? GPU_MODEL_URL : MODEL_URL;
    let cache: Cache | null = null;
    try {
        cache = await caches.open(CACHE);
    } catch (error) {
        logger.warn("cache storage unavailable, the model is fetched every load {error}", { error });
    }
    try {
        let model = await (await cache?.match(MODEL_URL_))?.arrayBuffer();
        if (!model) {
            onProgress("모델", 0, 0);
            model = await gmGet(MODEL_URL_, MODEL_TIMEOUT_MS, signal, (loaded, total) => onProgress("모델", loaded, total));
            await cache?.put(MODEL_URL_, new Response(model.slice(0))).catch((error) => logger.warn("could not cache the model {error}", { error }));
        }
        return { assets: { model, dbBase: DB_BASE, artistsUrl: ARTISTS_URL } };
    } catch (error) {
        if (signal.aborted) throw error;
        logger.warn("model not available {error}", { error });
        return { error: `${MODEL_URL_}: ${error instanceof Error ? error.message : String(error)}`, modelMissing: true };
    }
}
