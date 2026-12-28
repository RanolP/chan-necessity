// Lyrics for a detected song, from LRCLIB (lrclib.net): a free, keyless
// lyric database with `[mm:ss.xx]` timings, the same source Lyrs uses.
// A song's lyric is looked up once and kept in Cache Storage, so a VOD whose
// timeline is replayed costs one request per song.
//
// The detector names the song by its catalog title (Korean first when the
// catalog has one) and its vocal artists. LRCLIB files a song under its own
// title and language, so every title variant is tried, widening from
// title+artist to one query to the title alone; results are scored by title
// and artist similarity so a cover by another artist does not win. The entry
// whose duration is closest to the reference arrangement's is the recording
// the detector's position is timed on (an MV's intro is longer than the
// album track's), so the length breaks ties between entries of one song.
import { getLogger } from "../shared/logtape.ts";
import { parseLrc, type LyricLine } from "./lrc.ts";

const logger = getLogger(["lyrics", "source"]);

const API = "https://lrclib.net/api";
const CACHE = "chan-necessity-lyrics-v3";
const HIT_TTL_MS = 30 * 86_400_000;
const MISS_TTL_MS = 3 * 86_400_000;
const TIMEOUT_MS = 8000;
/** Below this score the best result is a different song; the weights are title 6, artist 3. */
const NEED_ARTIST = 5.4;
const NEED_TITLE_ONLY = 4.2;
/** Lines two entries must share before one can vouch for the other's timing. */
const PEER_MIN_LINES = 8;
/** A shared line this far (s) off the two entries' common shift is timed differently. */
const PEER_TOL_S = 1;
/** Score taken from an entry none of whose lines are timed like its peers'; above the length and onset bonuses' usual gaps. */
const PEER_WEIGHT = 4;
/** An entry agreeing with its peers less than this keeps the search widening. */
const PEER_OK = 0.9;

export interface LyricQuery {
    /** Every name of the song, original first; each is tried until an entry matches. */
    titles: string[];
    /** The detector's display artists, possibly several joined with ", ". */
    artist?: string;
    /**
     * Length of the reference arrangement the detector's position is measured
     * on, seconds. LRCLIB has one entry per recording (album track, MV, ...),
     * and a version's intro shifts every line time, so the entry whose
     * duration is closest to the arrangement's is the one timed like it.
     */
    refDur?: number;
    /**
     * Arrangement position where the singing starts, when known. The right
     * version's first lyric is timed at that position; an album track's is
     * timed near 0 while an MV's sits after its longer intro.
     */
    vocalPos?: number;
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

/** Time of the first non-empty timed line of an LRC, seconds. */
function firstTextTime(raw: string): number | undefined {
    for (const line of parseLrc(raw)) if (line.text) return line.t;
    return undefined;
}

interface TimedText {
    t: number;
    key: string;
}

/** Time differences (a - b) of the lines two lyrics share, matched in order (longest common subsequence). */
function sharedLineShifts(a: readonly TimedText[], b: readonly TimedText[]): number[] {
    const w = b.length + 1;
    const len = new Uint16Array((a.length + 1) * w);
    for (let i = a.length - 1; i >= 0; i--)
        for (let j = b.length - 1; j >= 0; j--)
            len[i * w + j] = a[i].key === b[j].key ? len[(i + 1) * w + j + 1] + 1 : Math.max(len[(i + 1) * w + j], len[i * w + j + 1]);
    const out: number[] = [];
    for (let i = 0, j = 0; i < a.length && j < b.length; ) {
        if (a[i].key === b[j].key) out.push(a[i++].t - b[j++].t);
        else if (len[(i + 1) * w + j] >= len[i * w + j + 1]) i++;
        else j++;
    }
    return out;
}

const medianOf = (xs: readonly number[]) => [...xs].sort((x, y) => x - y)[xs.length >> 1];

/**
 * How far each entry's line times agree with the other uploads of the song,
 * 0..1. Versions differ by one constant shift (the intro), so an entry whose
 * lines wander against that shift is mistimed partway through. Copies of one
 * upload count once; an entry with nothing to compare to is absent.
 */
function timingAgreement(list: readonly LrclibEntry[]): Map<LrclibEntry, number> {
    const distinct = new Map<string, { lines: TimedText[]; entries: LrclibEntry[] }>();
    for (const e of list) {
        const lines = parseLrc(e.syncedLyrics ?? "")
            .map((l) => ({ t: l.t, key: clean(l.text).replace(/ /g, "") }))
            .filter((l) => l.key);
        const id = lines.map((l) => l.t.toFixed(1)).join();
        const same = distinct.get(id);
        if (same) same.entries.push(e);
        else distinct.set(id, { lines, entries: [e] });
    }
    const out = new Map<LrclibEntry, number>();
    const groups = [...distinct.values()];
    for (const g of groups) {
        const agree: number[] = [];
        for (const other of groups) {
            if (other === g) continue;
            const shifts = sharedLineShifts(g.lines, other.lines);
            if (shifts.length < PEER_MIN_LINES) continue;
            const mid = medianOf(shifts);
            agree.push(shifts.filter((s) => Math.abs(s - mid) <= PEER_TOL_S).length / shifts.length);
        }
        if (agree.length) for (const e of g.entries) out.set(e, medianOf(agree));
    }
    return out;
}

function pick(list: readonly LrclibEntry[], q: LyricQuery): { entry: LrclibEntry; agreement: number } | null {
    const wantTitles = q.titles.filter((t) => t.trim());
    const wantArtist = q.artist ?? "";
    const need = wantArtist.trim() ? NEED_ARTIST : NEED_TITLE_ONLY;
    const named: { e: LrclibEntry; score: number }[] = [];
    for (const e of list) {
        if (e.instrumental || !e.syncedLyrics) continue;
        let title = 0;
        for (const t of wantTitles) title = Math.max(title, bestSimilarity(e.trackName ?? "", t));
        named.push({ e, score: title * 6 + (wantArtist.trim() ? bestSimilarity(e.artistName ?? "", wantArtist) * 3 : 0) });
    }
    // Only entries named like the song can say how it is timed.
    const agreement = timingAgreement(named.filter((n) => n.score >= need).map((n) => n.e));
    let best: LrclibEntry | null = null;
    let bestScore = 0;
    for (const { e, score } of named) {
        // A version closer in length to the reference arrangement breaks ties
        // between entries of the same song (album track vs MV vs live).
        const dur = q.refDur && e.duration ? 1.5 * Math.max(0, 1 - Math.abs(e.duration - q.refDur) / 30) : 0;
        // The first lyric should land where the singing starts in the arrangement.
        const first = firstTextTime(e.syncedLyrics ?? "");
        const vocal = q.vocalPos !== undefined && first !== undefined ? 2 * Math.max(0, 1 - Math.abs(first - q.vocalPos) / 8) : 0;
        const total = score + dur + vocal - PEER_WEIGHT * (1 - (agreement.get(e) ?? 1));
        if (total > bestScore) {
            bestScore = total;
            best = e;
        }
    }
    return best && bestScore >= need ? { entry: best, agreement: agreement.get(best) ?? 1 } : null;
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
    const titles = q.titles.map((t) => t.trim()).filter(Boolean);
    const artist = q.artist?.trim() ?? "";
    if (!titles.length) return null;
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
    // A result is the right recording once its length is within a couple of
    // seconds of the arrangement's; stop widening the search when it is, unless
    // the other uploads say its lines are mistimed.
    const closeEnough = (p: ReturnType<typeof pick>) =>
        !!p && p.agreement >= PEER_OK && !!q.refDur && !!p.entry.duration && Math.abs(p.entry.duration - q.refDur) <= 2.5;
    for (const title of titles) {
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
            if (closeEnough(pick(list, q))) break;
        }
        if (closeEnough(pick(list, q))) break;
    }
    const best = pick(list, q)?.entry;
    if (!best?.syncedLyrics) return null;
    const lines = parseLrc(best.syncedLyrics);
    if (!lines.length) return null;
    return { lines, title: best.trackName ?? titles[0], artist: best.artistName ?? artist, source: "lrclib" };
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
    const titles = q.titles.map((t) => t.trim()).filter(Boolean);
    if (!titles.length) return null;
    const key = `${clean(titles[0])}|${clean(q.artist ?? "")}|${q.refDur ? Math.round(q.refDur) : ""}|${q.vocalPos !== undefined ? Math.round(q.vocalPos / 4) : ""}`;
    const cached = await cacheRead(key);
    if (cached !== undefined) {
        logger.debug("lyrics {hit} {key}", { hit: cached ? "cached" : "no lyric", key });
        return cached;
    }
    const found = await search({ ...q, titles }, signal);
    if (signal.aborted) return null;
    logger.info("lyrics {found} {title} - {artist}", { found: found ? `${found.lines.length} lines` : "not found", title: titles[0], artist: q.artist ?? "" });
    await cacheWrite(key, found);
    return found;
}
