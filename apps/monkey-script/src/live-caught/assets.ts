// The files song detection needs, fetched once and kept in Cache Storage:
//   - the combined ONNX model and its CSLS hubness sidecar, hosted with the
//     chan-necessity release (not published yet: until it is, both fail with
//     "model not available" and the feature says so);
//   - the v0.6.0 music DB (~70 MB) and the work catalog from the
//     RanolP/live-caught release.
// GitHub release downloads redirect to hosts without CORS headers, so the
// defaults go through GM_xmlhttpRequest (@connect hosts). An override base
// for the model and hub (GM_setValue, e.g. a local server sending CORS
// headers) is fetched every load and never cached.
import { getLogger } from "../shared/logtape.ts";

const logger = getLogger(["live-caught", "assets"]);

export const MODEL_BASE = "https://github.com/RanolP/chan-necessity/releases/download/live-caught-v1/";
export const MODEL_FILE = "live-caught-v0.6.0.int8.onnx";
export const HUB_FILE = "live-caught-v0.6.0.hub.f32";
export const KEY_MODEL_BASE = "dev.liveCaughtModelBase";
const LC_RELEASE = "https://github.com/RanolP/live-caught/releases/download/v0.6.0/";
export const DB_URL = `${LC_RELEASE}live_caught_music_db_v0.6.0.lcvdb.npz`;
export const WORKS_URL = `${LC_RELEASE}catalog_works_v0.6.0.jsonl`;
export const WASM_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const CACHE = "chan-necessity-live-caught-v1";
const SMALL_TIMEOUT_MS = 30_000;
const BIG_TIMEOUT_MS = 10 * 60_000;

export interface Assets {
    model: ArrayBuffer;
    db: ArrayBuffer;
    hub: ArrayBuffer;
    works: string;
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
async function plainGet(url: string, timeout: number, signal: AbortSignal, onProgress?: (loaded: number, total: number) => void): Promise<ArrayBuffer> {
    const res = await fetch(url, { cache: "no-store", signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)]) });
    if (!res.ok) throw new Error(`${url} → HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body) return res.arrayBuffer();
    const reader = res.body.getReader();
    const parts: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        loaded += value.length;
        onProgress?.(loaded, total);
    }
    const out = new Uint8Array(loaded);
    let o = 0;
    for (const p of parts) {
        out.set(p, o);
        o += p.length;
    }
    return out.buffer;
}

export async function loadAssets(onProgress: AssetProgress, signal: AbortSignal): Promise<AssetResult> {
    const override = String(GM_getValue(KEY_MODEL_BASE, "") || "").trim();
    const base = override || MODEL_BASE;
    let cache: Cache | null = null;
    try {
        cache = await caches.open(CACHE);
    } catch (error) {
        logger.warn("cache storage unavailable, assets are fetched every load {error}", { error });
    }
    const get = async (url: string, name: string, bypassCache: boolean, timeout: number, direct: boolean) => {
        const hit = bypassCache ? null : await cache?.match(url);
        if (hit) return hit.arrayBuffer();
        const progress = (loaded: number, total: number) => onProgress(name, loaded, total);
        progress(0, 0);
        const buf = direct ? await plainGet(url, timeout, signal, progress) : await gmGet(url, timeout, signal, progress);
        if (!bypassCache) await cache?.put(url, new Response(buf.slice(0))).catch((error) => logger.warn("could not cache {url} {error}", { url, error }));
        return buf;
    };
    let model: ArrayBuffer;
    let hub: ArrayBuffer;
    try {
        // Model first: it is the likelier miss and the small one, so a
        // missing model never costs the 70 MB DB download.
        model = await get(base + MODEL_FILE, "모델", !!override, SMALL_TIMEOUT_MS * 4, !!override);
        hub = await get(base + HUB_FILE, "허브", !!override, SMALL_TIMEOUT_MS, !!override);
    } catch (error) {
        if (signal.aborted) throw error;
        logger.warn("model not available {base} {error}", { base, error });
        return { error: `${base}${MODEL_FILE}: ${error instanceof Error ? error.message : String(error)}`, modelMissing: true };
    }
    try {
        const works = new TextDecoder().decode(await get(WORKS_URL, "카탈로그", false, SMALL_TIMEOUT_MS, false));
        const db = await get(DB_URL, "DB", false, BIG_TIMEOUT_MS, false);
        return { assets: { model, db, hub, works } };
    } catch (error) {
        if (signal.aborted) throw error;
        logger.warn("db or catalog unavailable {error}", { error });
        return { error: error instanceof Error ? error.message : String(error), modelMissing: false };
    }
}
