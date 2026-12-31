// Lyrics for a detected song: asks the lyric providers for candidates, picks
// the one timed like the detected recording, and keeps it. A song's lyric is
// looked up once and kept in Cache Storage, so a VOD whose timeline is
// replayed costs one lookup per song.
//
// The detector names the song by its catalog title (Korean first when the
// catalog has one) and its vocal artists. A provider files a song under its
// own title and language, so every title variant is tried; results are scored
// by title and artist similarity so a cover by another artist does not win.
// The candidate whose duration is closest to the reference arrangement's is
// the recording the detector's position is timed on (an MV's intro is longer
// than the album track's), so the length breaks ties between candidates of
// one song. Candidates of all providers are compared together.
import { getLogger } from "../shared/logtape.ts";
import type { LyricLine } from "./lrc.ts";
import { lrclib } from "./lrclib.ts";
import type { LyricCandidate, LyricProvider } from "./provider.ts";

const logger = getLogger(["lyrics", "source"]);

/** Asked in this order; a later one only when no candidate so far fits. */
const PROVIDERS: readonly LyricProvider[] = [lrclib];
const CACHE = "chan-necessity-lyrics-v5";
const HIT_TTL_MS = 30 * 86_400_000;
const MISS_TTL_MS = 3 * 86_400_000;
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
/** A line is retimed only when at least this many other uploads time it. */
const RETIME_MIN_PEERS = 3;
/** Most shared lines on each side that say how far apart two uploads are around a line. */
const RETIME_WINDOW = 6;
/** Below this share of lines in the song's own script, an upload is a romanization or a translation. */
const FOREIGN_BELOW = 0.1;
/** At least this share makes an upload the original; the rest may be English lines. */
const ORIGINAL_FROM = 0.3;
/** Two uploads are of one recording when their lengths (s) are this close, ... */
const SAME_LENGTH_S = 3;
/** ... and this share of one's lines start with a line of the other, ... */
const SAME_STARTS = 0.8;
/** ... give or take this long (s), after a common shift of at most `SAME_SHIFT_S`. Uploads of different songs reach 0.6. */
const SAME_START_TOL_S = 0.5;
const SAME_SHIFT_S = 1;

export interface LyricQuery {
    /** Every name of the song, original first; each is tried until an entry matches. */
    titles: string[];
    /** The detector's display artists, possibly several joined with ", ". */
    artist?: string;
    /**
     * Length of the reference arrangement the detector's position is measured
     * on, seconds. A song has one entry per recording (album track, MV, ...),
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
    /** Id of the provider it came from, for the log. */
    source: string;
}

/** A candidate and the provider that gave it. */
interface Entry extends LyricCandidate {
    source: string;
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
 * each bracketed part on its own. Providers often file a song under one title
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

/** Time of the first line with text, seconds. */
const firstTextTime = (lines: readonly LyricLine[]) => lines.find((l) => l.text)?.t;

interface TimedText {
    t: number;
    key: string;
}

/** Index pairs of the lines two lyrics share, matched in order (longest common subsequence). */
function sharedLines(a: readonly TimedText[], b: readonly TimedText[]): [number, number][] {
    const w = b.length + 1;
    const len = new Uint16Array((a.length + 1) * w);
    for (let i = a.length - 1; i >= 0; i--)
        for (let j = b.length - 1; j >= 0; j--)
            len[i * w + j] = a[i].key === b[j].key ? len[(i + 1) * w + j + 1] + 1 : Math.max(len[(i + 1) * w + j], len[i * w + j + 1]);
    const out: [number, number][] = [];
    for (let i = 0, j = 0; i < a.length && j < b.length; ) {
        if (a[i].key === b[j].key) out.push([i++, j++]);
        else if (len[(i + 1) * w + j] >= len[i * w + j + 1]) i++;
        else j++;
    }
    return out;
}

const medianOf = (xs: readonly number[]) => [...xs].sort((x, y) => x - y)[xs.length >> 1];

interface Upload {
    lines: TimedText[];
    entries: Entry[];
}

/** The entries grouped by line times: copies of one upload are one voice. */
function distinctUploads(list: readonly Entry[]): Upload[] {
    const distinct = new Map<string, Upload>();
    for (const e of list) {
        const lines = e.lines
            .map((l) => ({ t: l.t, key: clean(l.text).replace(/ /g, "") }))
            .filter((l) => l.key);
        const id = lines.map((l) => l.t.toFixed(1)).join();
        const same = distinct.get(id);
        if (same) same.entries.push(e);
        else distinct.set(id, { lines, entries: [e] });
    }
    return [...distinct.values()];
}

/**
 * How far each entry's line times agree with the other uploads of the song,
 * 0..1. Versions differ by one constant shift (the intro), so an entry whose
 * lines wander against that shift is mistimed partway through. Copies of one
 * upload count once; an entry with nothing to compare to is absent.
 */
function timingAgreement(list: readonly Entry[]): Map<Entry, number> {
    const out = new Map<Entry, number>();
    const groups = distinctUploads(list);
    for (const g of groups) {
        const agree: number[] = [];
        for (const other of groups) {
            if (other === g) continue;
            const shifts = sharedLines(g.lines, other.lines).map(([i, j]) => g.lines[i].t - other.lines[j].t);
            if (shifts.length < PEER_MIN_LINES) continue;
            const mid = medianOf(shifts);
            agree.push(shifts.filter((s) => Math.abs(s - mid) <= PEER_TOL_S).length / shifts.length);
        }
        if (agree.length) for (const e of g.entries) out.set(e, medianOf(agree));
    }
    return out;
}

/** For each line, how many lines in a row around it carry the same words. */
function runLengths(lines: readonly TimedText[]): number[] {
    const out: number[] = [];
    for (let i = 0; i < lines.length; ) {
        let end = i + 1;
        while (end < lines.length && lines[end].key === lines[i].key) end++;
        const n = end - i;
        while (i < end) out[i++] = n;
    }
    return out;
}

/**
 * The entry's lines, each moved to where most uploads of the song put it. The
 * upload cut to the arrangement's length can be the only one of its kind and
 * still have single lines stamped a second or two late. Every other upload
 * votes for a line's time after its own shift around that line is taken out,
 * so a different intro or interlude length does not count as a disagreement.
 */
function retimed(entry: Entry, peers: readonly Entry[]): LyricLine[] {
    const lines = entry.lines;
    const uploads = distinctUploads(peers);
    const own = uploads.find((u) => u.entries.includes(entry));
    if (!own) return lines;
    const votes = own.lines.map((l) => [l.t]);
    const ownRuns = runLengths(own.lines);
    for (const other of uploads) {
        if (other === own) continue;
        const shared = sharedLines(own.lines, other.lines);
        if (shared.length < PEER_MIN_LINES) continue;
        const otherRuns = runLengths(other.lines);
        const shifts = shared.map(([i, j]) => own.lines[i].t - other.lines[j].t);
        shared.forEach(([i, j], n) => {
            // A repeated line missing from one upload leaves no telling which repeat is which.
            if (ownRuns[i] !== otherRuns[j]) return;
            // The same number of lines on both sides keeps a line next to a longer interlude on its own side of it.
            const reach = Math.min(RETIME_WINDOW, n, shifts.length - 1 - n);
            const around = medianOf(shifts.slice(n - reach, n + reach + 1));
            votes[i].push(other.lines[j].t + around);
        });
    }
    let i = 0;
    let last = 0;
    return lines.map((line) => {
        // `own.lines` is `lines` without the gaps and symbol-only rows.
        const vote = clean(line.text) ? votes[i++] : undefined;
        const t = vote && vote.length > RETIME_MIN_PEERS ? Math.round(medianOf(vote) * 100) / 100 : line.t;
        last = Math.max(last, t);
        return { t: last, text: line.text };
    });
}

const KANA = /[\u3040-\u30ff]/;
const HANGUL = /[\uac00-\ud7a3]/;
const CJK = /[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]/;
/** A word that reads as Japanese syllables in Latin letters. */
const ROMAJI = /^(?:(?:[kgsztdnhbpmyrwjfv]|[kgnhbpmrj]y|sh|ch|ts|kk|ss|tt|pp|ssh|tch|cch|tts)?[aiueoāīūēō]|n(?![aiueo]))+$/;

const scriptShare = (lines: readonly LyricLine[], script: RegExp) => {
    const sung = lines.filter((l) => l.text);
    return sung.length ? sung.filter((l) => script.test(l.text)).length / sung.length : 0;
};

function isRomaji(lines: readonly LyricLine[]): boolean {
    const words = lines.flatMap((l) => l.text.toLowerCase().match(/[a-zāīūēō]+/g) ?? []);
    return words.filter((w) => ROMAJI.test(w)).length > words.length * 0.7;
}

/** The script the song is written in when `lines` are only a romanization or translation of it, else null. */
function missingScript(lines: readonly LyricLine[], q: LyricQuery): RegExp | null {
    if (scriptShare(lines, CJK) >= FOREIGN_BELOW) return null;
    // An English song has a Latin title, and a dub of it in another language is not its original.
    const title = q.titles[0] ?? "";
    if (KANA.test(title) || isRomaji(lines)) return KANA;
    if (HANGUL.test(title)) return HANGUL;
    return CJK.test(title) ? CJK : null;
}

/** Whether two uploads are timed on one recording, told without comparing words. */
function sameRecording(a: Entry, b: Entry): boolean {
    if (a.duration && b.duration && Math.abs(a.duration - b.duration) > SAME_LENGTH_S) return false;
    const starts = [a, b].map((e) => e.lines.filter((l) => l.text).map((l) => l.t));
    if (Math.min(starts[0].length, starts[1].length) < PEER_MIN_LINES) return false;
    const near = (x: number, ys: readonly number[]) => ys.some((y) => Math.abs(x - y) <= SAME_START_TOL_S);
    for (let shift = -SAME_SHIFT_S; shift <= SAME_SHIFT_S + 1e-6; shift += 0.1) {
        const moved = starts[0].map((t) => t + shift);
        // One upload may split a line the other keeps whole, so either side matching is enough.
        const share = Math.max(moved.filter((t) => near(t, starts[1])).length / moved.length, starts[1].filter((t) => near(t, moved)).length / starts[1].length);
        if (share >= SAME_STARTS) return true;
    }
    return false;
}

interface Pick {
    entry: Entry;
    agreement: number;
    peers: Entry[];
    /** False when only a romanization or translation of the song was found so far. */
    original: boolean;
}

function pick(list: readonly Entry[], q: LyricQuery): Pick | null {
    const wantTitles = q.titles.filter((t) => t.trim());
    const wantArtist = q.artist ?? "";
    const need = wantArtist.trim() ? NEED_ARTIST : NEED_TITLE_ONLY;
    const named: { e: Entry; score: number }[] = [];
    for (const e of list) {
        let title = 0;
        for (const t of wantTitles) title = Math.max(title, bestSimilarity(e.title, t));
        named.push({ e, score: title * 6 + (wantArtist.trim() ? bestSimilarity(e.artist, wantArtist) * 3 : 0) });
    }
    // Only entries named like the song can say how it is timed.
    const peers = named.filter((n) => n.score >= need).map((n) => n.e);
    const agreement = timingAgreement(peers);
    const ranked = named.map(({ e, score }) => {
        // A version closer in length to the reference arrangement breaks ties
        // between entries of the same song (album track vs MV vs live).
        const dur = q.refDur && e.duration ? 1.5 * Math.max(0, 1 - Math.abs(e.duration - q.refDur) / 30) : 0;
        // The first lyric should land where the singing starts in the arrangement.
        const first = firstTextTime(e.lines);
        const vocal = q.vocalPos !== undefined && first !== undefined ? 2 * Math.max(0, 1 - Math.abs(first - q.vocalPos) / 8) : 0;
        return { e, total: score + dur + vocal - PEER_WEIGHT * (1 - (agreement.get(e) ?? 1)) };
    });
    ranked.sort((a, b) => b.total - a.total);
    const best = ranked[0];
    if (!best || best.total < need) return null;
    const script = missingScript(best.e.lines, q);
    // The same recording's upload in the song's own script reads better at the same times.
    const written = script && ranked.find(({ e }) => peers.includes(e) && scriptShare(e.lines, script) >= ORIGINAL_FROM && sameRecording(best.e, e));
    const entry = written ? written.e : best.e;
    return { entry, agreement: agreement.get(entry) ?? 1, peers, original: !script || !!written };
}

// ---- search ---------------------------------------------------------------

/** `failed`: a provider could not answer, so finding nothing does not mean there is no lyric. */
async function search(q: LyricQuery, providers: readonly LyricProvider[], signal: AbortSignal): Promise<{ found: Lyrics | null; failed: boolean }> {
    const artist = q.artist?.trim() ?? "";
    const list = new Map<string, Entry>();
    let failed = false;
    // A result is the right recording once its length is within a couple of
    // seconds of the arrangement's; stop widening the search when it is, unless
    // the other uploads say its lines are mistimed or it is not in the song's
    // own script.
    const fits = () => {
        const p = pick([...list.values()], q);
        return !!p && p.original && p.agreement >= PEER_OK && !!q.refDur && !!p.entry.duration && Math.abs(p.entry.duration - q.refDur) <= 2.5;
    };
    widen: for (const provider of providers) {
        for (const title of q.titles) {
            for (const run of provider.searches(title, artist)) {
                try {
                    for (const c of await run(signal)) {
                        const id = `${provider.id}:${c.id}`;
                        if (c.lines.length && !list.has(id)) list.set(id, { ...c, source: provider.id });
                    }
                } catch (error) {
                    if (signal.aborted) return { found: null, failed: true };
                    failed = true;
                    logger.warn("{provider} search failed {title} {error}", { provider: provider.id, title, error });
                }
                if (fits()) break widen;
            }
        }
    }
    const picked = pick([...list.values()], q);
    if (!picked) return { found: null, failed };
    const { title, artist: by, source } = picked.entry;
    return { found: { lines: retimed(picked.entry, picked.peers), title, artist: by, source }, failed };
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

/** The lyric for a detected song, or null when no provider has a synced lyric for it. */
export async function lookupLyrics(q: LyricQuery, signal: AbortSignal, providers: readonly LyricProvider[] = PROVIDERS): Promise<Lyrics | null> {
    const titles = q.titles.map((t) => t.trim()).filter(Boolean);
    if (!titles.length) return null;
    const key = `${clean(titles[0])}|${clean(q.artist ?? "")}|${q.refDur ? Math.round(q.refDur) : ""}|${q.vocalPos !== undefined ? Math.round(q.vocalPos / 4) : ""}`;
    const cached = await cacheRead(key);
    if (cached !== undefined) {
        logger.debug("lyrics {hit} {key}", { hit: cached ? "cached" : "no lyric", key });
        return cached;
    }
    const { found, failed } = await search({ ...q, titles }, providers, signal);
    if (signal.aborted) return null;
    logger.info("lyrics {found} {title} - {artist}", { found: found ? `${found.lines.length} lines from ${found.source}` : "not found", title: titles[0], artist: q.artist ?? "" });
    // An outage is not a missing lyric: ask again the next time the song is detected.
    if (found || !failed) await cacheWrite(key, found);
    return found;
}
