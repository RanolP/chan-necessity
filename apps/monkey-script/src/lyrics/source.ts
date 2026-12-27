// Lyrics for a detected song, from LRCLIB (lrclib.net): a free, keyless
// lyric database with `[mm:ss.xx]` timings, the same source Lyrs uses.
// A song's lyric is looked up once and kept in Cache Storage, so a VOD whose
// timeline is replayed costs one request per song.
//
// The detector names the song by its catalog title and its vocal artists
// (`"A, B"`). LRCLIB search is full text, so the first try is exact
// title+artist, then the same as one query, then the title alone; the
// results are scored by title and artist similarity so a cover by another
// artist does not win over the original.
import { getLogger } from "../shared/logtape.ts";
import { parseLrc, type LyricLine } from "./lrc.ts";

const logger = getLogger(["lyrics", "source"]);

const API = "https://lrclib.net/api";
const CACHE = "chan-necessity-lyrics-v1";
const HIT_TTL_MS = 30 * 86_400_000;
const MISS_TTL_MS = 3 * 86_400_000;
const TIMEOUT_MS = 8000;
/** Below this score the best result is a different song; the weights are title 6, artist 3. */
const NEED_ARTIST = 5.4;
const NEED_TITLE_ONLY = 4.2;

export interface LyricQuery {
    title: string;
    /** The detector's display artists, possibly several joined with ", ". */
    artist?: string;
}

export interface Lyrics {
    lines: LyricLine[];
    title: string;
    artist: string;
    /** Where it came from, for the log. */
    source: string;
}

interface LrclibEntry {
    id?: number;
    trackName?: string;
    artistName?: string;
    albumName?: string;
    duration?: number;
    instrumental?: boolean;
    plainLyrics?: string | null;
    syncedLyrics?: string | null;
}

interface CacheEntry {
    at: number;
    data: Lyrics | null;
}

// ---- matching -------------------------------------------------------------

const BRACKETED = /[(（[【]([^)）\]】]*)[)）\]】]/g;
const FEATURING = /\b(feat\.?|ft\.?|featuring|prod\.?)\b.*$/u;

/** For comparing two names: case and punctuation do not count. */
function clean(s: string): string {
    return s
        .normalize("NFKC")
        .toLowerCase()
        .replace(FEATURING, " ")
        .replace(/[^\p{L}\p{N}]+/gu, " ")
        .trim();
}

/**
 * The names to compare: the whole name, it without its bracketed parts, and
 * each bracketed part on its own. LRCLIB often files a song under one title
 * with the other in brackets ("Through the Night (밤편지)"), and the
 * detector's title may be either one.
 */
function variants(s: string): string[] {
    const out = new Set<string>();
    const add = (x: string) => {
        const c = clean(x);
        if (c) out.add(c);
    };
    add(s);
    add(s.replace(BRACKETED, " "));
    for (const m of s.matchAll(BRACKETED)) add(m[1] ?? "");
    return [...out];
}

function bigrams(s: string): Map<string, number> {
    const cps = Array.from(s.replace(/\s+/g, ""));
    const m = new Map<string, number>();
    if (cps.length === 1) m.set(cps[0], 1);
    for (let i = 0; i + 1 < cps.length; i++) {
        const g = cps[i] + cps[i + 1];
        m.set(g, (m.get(g) ?? 0) + 1);
    }
    return m;
}

/** Dice coefficient over character bigrams, 0..1; a contained name counts as a near match. */
function similarity(a: string, b: string): number {
    if (!a || !b) return 0;
    if (a === b) return 1;
    const A = bigrams(a);
    const B = bigrams(b);
    let hit = 0;
    let total = 0;
    for (const [g, n] of A) {
        total += n;
        const other = B.get(g);
        if (other) hit += Math.min(n, other);
    }
    for (const n of B.values()) total += n;
    const dice = total ? (2 * hit) / total : 0;
    return a.includes(b) || b.includes(a) ? Math.max(dice, 0.86) : dice;
}

/** The best similarity between any two of each name's variants. */
function bestSimilarity(a: string, b: string): number {
    let best = 0;
    for (const x of variants(a)) for (const y of variants(b)) best = Math.max(best, similarity(x, y));
    return best;
}

function pick(list: readonly LrclibEntry[], q: LyricQuery): LrclibEntry | null {
    const wantTitle = q.title;
    const wantArtist = q.artist ?? "";
    let best: LrclibEntry | null = null;
    let bestScore = 0;
    for (const e of list) {
        if (e.instrumental || !e.syncedLyrics) continue;
        const score = bestSimilarity(e.trackName ?? "", wantTitle) * 6 + (wantArtist.trim() ? bestSimilarity(e.artistName ?? "", wantArtist) * 3 : 0);
        if (score > bestScore) {
            bestScore = score;
            best = e;
        }
    }
    return bestScore >= (wantArtist.trim() ? NEED_ARTIST : NEED_TITLE_ONLY) ? best : null;
}

// ---- LRCLIB ---------------------------------------------------------------

function entryOf(x: unknown): LrclibEntry | null {
    if (!x || typeof x !== "object") return null;
    const o = x as Record<string, unknown>;
    if (typeof o.trackName !== "string") return null;
    return {
        id: typeof o.id === "number" ? o.id : undefined,
        trackName: o.trackName,
        artistName: typeof o.artistName === "string" ? o.artistName : "",
        albumName: typeof o.albumName === "string" ? o.albumName : undefined,
        duration: typeof o.duration === "number" ? o.duration : undefined,
        instrumental: o.instrumental === true,
        plainLyrics: typeof o.plainLyrics === "string" ? o.plainLyrics : null,
        syncedLyrics: typeof o.syncedLyrics === "string" ? o.syncedLyrics : null,
    };
}

async function getJson(url: string, signal: AbortSignal): Promise<unknown> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
    const onAbort = () => ctrl.abort();
    signal.addEventListener("abort", onAbort, { once: true });
    try {
        const res = await fetch(url, { signal: ctrl.signal, headers: { Accept: "application/json" } });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return await res.json();
    } finally {
        clearTimeout(timer);
        signal.removeEventListener("abort", onAbort);
    }
}

async function search(q: LyricQuery, signal: AbortSignal): Promise<Lyrics | null> {
    const title = q.title.trim();
    const artist = q.artist?.trim() ?? "";
    if (!title) return null;
    const list: LrclibEntry[] = [];
    const seen = new Set<string>();
    const add = (raw: unknown) => {
        for (const x of Array.isArray(raw) ? raw : [raw]) {
            const e = entryOf(x);
            if (!e) continue;
            const id = String(e.id ?? `${e.trackName}|${e.artistName}`);
            if (seen.has(id)) continue;
            seen.add(id);
            list.push(e);
        }
    };
    const tries: string[] = [];
    if (artist) tries.push(`search?${new URLSearchParams({ track_name: title, artist_name: artist })}`);
    tries.push(`search?${new URLSearchParams({ q: [title, artist].filter(Boolean).join(" ") })}`);
    tries.push(`search?${new URLSearchParams({ q: title })}`);
    for (const path of tries) {
        try {
            add(await getJson(`${API}/${path}`, signal));
        } catch (error) {
            if (signal.aborted) return null;
            logger.warn("lrclib search failed {path} {error}", { path, error });
        }
        if (pick(list, q)) break;
    }
    const best = pick(list, q);
    if (!best?.syncedLyrics) return null;
    const lines = parseLrc(best.syncedLyrics);
    if (!lines.length) return null;
    return { lines, title: best.trackName ?? title, artist: best.artistName ?? artist, source: "lrclib" };
}

// ---- cache ----------------------------------------------------------------

const memory = new Map<string, CacheEntry>();
const cacheUrl = (key: string) => `https://lyrics.chan-necessity.invalid/v1/${encodeURIComponent(key)}`;
let opened: Promise<Cache | null> | null = null;

function openCache(): Promise<Cache | null> {
    opened ??= (async () => {
        try {
            return await caches.open(CACHE);
        } catch (error) {
            logger.warn("cache storage unavailable, lyrics are fetched every time {error}", { error });
            return null;
        }
    })();
    return opened;
}

const fresh = (entry: CacheEntry) => Date.now() - entry.at < (entry.data ? HIT_TTL_MS : MISS_TTL_MS);

async function cacheRead(key: string): Promise<Lyrics | null | undefined> {
    const mem = memory.get(key);
    if (mem && fresh(mem)) return mem.data;
    const cache = await openCache();
    const res = cache ? await cache.match(cacheUrl(key)).catch(() => undefined) : undefined;
    if (!res) return undefined;
    try {
        const entry = (await res.json()) as CacheEntry;
        if (!entry || typeof entry.at !== "number" || !fresh(entry)) return undefined;
        memory.set(key, entry);
        return entry.data;
    } catch {
        return undefined;
    }
}

async function cacheWrite(key: string, data: Lyrics | null) {
    const entry: CacheEntry = { at: Date.now(), data };
    memory.set(key, entry);
    const cache = await openCache();
    await cache?.put(cacheUrl(key), new Response(JSON.stringify(entry), { headers: { "content-type": "application/json" } })).catch(() => {});
}

/** The lyric for a detected song, or null when LRCLIB has no synced lyric for it. */
export async function lookupLyrics(q: LyricQuery, signal: AbortSignal): Promise<Lyrics | null> {
    if (!q.title.trim()) return null;
    const key = `${clean(q.title)}|${clean(q.artist ?? "")}`;
    const cached = await cacheRead(key);
    if (cached !== undefined) {
        logger.debug("lyrics {hit} {key}", { hit: cached ? "cached" : "no lyric", key });
        return cached;
    }
    const found = await search(q, signal);
    if (signal.aborted) return null;
    logger.info("lyrics {found} {title} - {artist}", { found: found ? `${found.lines.length} lines` : "not found", title: q.title, artist: q.artist ?? "" });
    await cacheWrite(key, found);
    return found;
}
