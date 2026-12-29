// LRCLIB (lrclib.net): a free, keyless lyric database with `[mm:ss.xx]`
// timings, the same source Lyrs uses. It has one entry per upload, so a song
// usually comes back several times, timed on different recordings.
import { parseLrc } from "./lrc.ts";
import type { LyricCandidate, LyricProvider, LyricSearch } from "./provider.ts";

const API = "https://lrclib.net/api";
const TIMEOUT_MS = 8000;

function candidateOf(x: unknown): LyricCandidate | null {
    if (!x || typeof x !== "object") return null;
    const o = x as Record<string, unknown>;
    if (typeof o.trackName !== "string" || typeof o.syncedLyrics !== "string" || o.instrumental === true) return null;
    const artist = typeof o.artistName === "string" ? o.artistName : "";
    return {
        id: String(o.id ?? `${o.trackName}|${artist}`),
        title: o.trackName,
        artist,
        duration: typeof o.duration === "number" ? o.duration : undefined,
        lines: parseLrc(o.syncedLyrics),
    };
}

const search =
    (params: Record<string, string>): LyricSearch =>
    async (signal) => {
        const res = await fetch(`${API}/search?${new URLSearchParams(params)}`, {
            signal: AbortSignal.any([signal, AbortSignal.timeout(TIMEOUT_MS)]),
            headers: { Accept: "application/json" },
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const found: unknown = await res.json();
        return (Array.isArray(found) ? found : [found]).map(candidateOf).filter((c) => c !== null);
    };

export const lrclib: LyricProvider = {
    id: "lrclib",
    searches: (title, artist) =>
        artist
            ? [search({ track_name: title, artist_name: artist }), search({ q: `${title} ${artist}` }), search({ q: title })]
            : [search({ q: title })],
};
