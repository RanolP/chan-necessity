// Fetch-based `ReadFn` for the lcvt1 DB: whole files are checked against the
// manifest sha256 and kept in Cache Storage under that hash; ranges (one
// song's Stage-2 blob) are cached per range.
import type { ReadFn } from "./lcvt1.ts";

const CACHE_NAME = "live-caught-lcvt1";

async function sha256Hex(b: Uint8Array): Promise<string> {
    const d = new Uint8Array(await crypto.subtle.digest("SHA-256", b as BufferSource));
    return Array.from(d, (x) => x.toString(16).padStart(2, "0")).join("");
}

async function openCache(): Promise<Cache | null> {
    try {
        return await caches.open(CACHE_NAME);
    } catch {
        return null;
    }
}

// About 2-3% of the Range requests to GitHub Pages fail with a network
// TypeError ("Failed to fetch") in a browser worker; retried, they succeed.
async function fetchOnce(url: string, init: RequestInit | undefined): Promise<Response> {
    for (let attempt = 1; ; attempt++) {
        try {
            return await fetch(url, init);
        } catch (error) {
            if (!(error instanceof TypeError) || attempt >= 4) throw error;
            await new Promise((r) => setTimeout(r, 250 * attempt));
        }
    }
}

async function fetchBytes(url: string, range?: [number, number]): Promise<Uint8Array> {
    const res = await fetchOnce(url, range ? { headers: { Range: `bytes=${range[0]}-${range[0] + range[1] - 1}` } } : undefined);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const b = new Uint8Array(await res.arrayBuffer());
    // a server that ignores Range answers 200 with the whole file
    return range && res.status === 200 ? b.slice(range[0], range[0] + range[1]) : b;
}

export function httpSource(base: string): ReadFn {
    const root = base.endsWith("/") ? base : `${base}/`;
    return async (path, range, sha) => {
        const url = root + path;
        if (!sha) return fetchBytes(url, range);
        const cache = await openCache();
        const key = `${url}?sha256=${sha}${range ? `&range=${range[0]}-${range[1]}` : ""}`;
        const hit = await cache?.match(key);
        if (hit) return new Uint8Array(await hit.arrayBuffer());
        const b = await fetchBytes(url, range);
        if (!range && (await sha256Hex(b)) !== sha) throw new Error(`${path}: sha256 mismatch`);
        await cache?.put(key, new Response(b as BodyInit)).catch(() => {});
        return b;
    };
}
