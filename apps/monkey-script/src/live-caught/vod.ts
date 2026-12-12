// Whole-recording audio for a Chzzk VOD (chzzk.naver.com/video/<no>), fetched
// in the background as 16 kHz mono PCM in media-time order.
//
// Request chain (all reads the page itself makes, nothing is posted):
//   1. GET api.chzzk.naver.com/service/v3.1/videos/<no>
//        -> videoId, inKey, duration, liveRewindPlaybackJson
//   2a. normal VOD (inKey): GET apis.naver.com/neonplayer/vodplay/v2/playback/
//        <videoId>?key=<inKey>  (Accept: application/dash+xml) -> an MPD whose
//        nvod:m3u attribute is the HLS master playlist URL;
//   2b. live replay (no inKey): liveRewindPlaybackJson.media[0].path is the
//        HLS master playlist URL.
//   3. master -> the lowest-bandwidth variant (144p; audio is muxed with the
//        video, never a separate track; ~26 KB/s in all) -> its media playlist.
//   4. segments: 4 s MPEG-TS (normal VOD) or 1 s fMP4 parts + EXT-X-MAP init
//        (live replay). The playlists name segments without the query token
//        that authorises them, so each segment URL takes the playlist's query.
// A segment's media time is the sum of the EXTINF before it, which matches
// the <video> time the player shows (it offsets by the first audio PTS).
import { getLogger } from "../shared/logtape.ts";
import { demuxTsAudio, splitAdts } from "../shared/mpegts.ts";

const logger = getLogger(["live-caught", "vod"]);

export const SR = 16000;
const CONCURRENCY = 8;
const LOOKAHEAD = 12; // units fetched ahead of the one being pushed
const FMP4_PARTS_PER_UNIT = 8;
const RETRIES = 4;
/** PCM may run this far ahead of what the worker reports processed. */
const MAX_AHEAD_S = 90;

/** Why the whole recording cannot be fetched; the page falls back to live. */
export class VodUnavailable extends Error {}

interface Unit {
    index: number;
    start: number;
    end: number;
    /** TS: the audio ADTS bytes. fMP4: init + parts as one decodable file. */
    fetch(signal: AbortSignal): Promise<Uint8Array>;
}
export interface VodPlan {
    videoNo: string;
    kind: "ts" | "fmp4";
    /** Seconds, from the video API. */
    duration: number;
    /** Seconds the playlist covers. */
    covered: number;
    units: Unit[];
    playlist: string;
}
export interface VodSink {
    pcm(t0: number, pcm: Float32Array): void;
    reset(): void;
    flush(): void;
    /** Seconds the worker has processed since the last reset. */
    processed(): number;
    progress(pushedSeconds: number): void;
}
export interface VodStats {
    pushedSeconds: number;
    wallMs: number;
    units: number;
    missing: number[];
    bytes: number;
}

const bare = (url: string) => {
    const u = new URL(url);
    return u.origin + u.pathname;
};
const sleep = (ms: number, signal: AbortSignal) =>
    new Promise<void>((resolve, reject) => {
        if (signal.aborted) return reject(signal.reason);
        const t = setTimeout(resolve, ms);
        signal.addEventListener("abort", () => (clearTimeout(t), reject(signal.reason)), { once: true });
    });

// 429, 5xx and network errors are retried with backoff; anything else (a
// 400/403/404 is final) throws at once. Each failure logs the URL without
// its token and the status.
async function getBytes(url: string, signal: AbortSignal, init: RequestInit = {}): Promise<Uint8Array> {
    let last: unknown;
    for (let attempt = 0; attempt <= RETRIES; attempt++) {
        if (attempt) await sleep(400 * 2 ** (attempt - 1) + Math.random() * 200, signal);
        try {
            const res = await fetch(url, { ...init, signal });
            if (res.ok) return new Uint8Array(await res.arrayBuffer());
            logger.warn("vod fetch failed {url} {status} {attempt}", { url: bare(url), status: res.status, attempt });
            last = new Error(`HTTP ${res.status}`);
            if (res.status !== 429 && res.status < 500) break;
        } catch (error) {
            if (signal.aborted) throw error;
            logger.warn("vod fetch failed {url} {status} {attempt}", { url: bare(url), status: "network", attempt });
            last = error;
        }
    }
    throw last instanceof Error ? last : new Error(String(last));
}
const getText = async (url: string, signal: AbortSignal, init?: RequestInit) => new TextDecoder().decode(await getBytes(url, signal, init));

// A relative URL in a playlist takes the playlist's own query token.
function resolve(rel: string, playlist: string): string {
    const base = new URL(playlist);
    const u = new URL(rel, base);
    if (!u.search) u.search = base.search;
    return u.href;
}

interface Playlist {
    url: string;
    map: string | null;
    items: { uri: string; dur: number }[];
}
function parseMedia(text: string, url: string): Playlist {
    const items: Playlist["items"] = [];
    let map: string | null = null;
    let dur = 0;
    for (const raw of text.split(/\r?\n/)) {
        const line = raw.trim();
        if (line.startsWith("#EXTINF:")) dur = parseFloat(line.slice(8));
        else if (line.startsWith("#EXT-X-MAP:")) {
            const m = /URI="([^"]+)"/.exec(line);
            if (m) map = resolve(m[1], url);
        } else if (line && !line.startsWith("#")) {
            items.push({ uri: resolve(line, url), dur });
            dur = 0;
        }
    }
    return { url, map, items };
}

async function mediaPlaylist(masterUrl: string, signal: AbortSignal): Promise<Playlist> {
    const text = await getText(masterUrl, signal);
    if (!text.includes("#EXT-X-STREAM-INF")) return parseMedia(text, masterUrl);
    const lines = text.split(/\r?\n/).map((l) => l.trim());
    let best: { bw: number; uri: string } | null = null;
    for (let i = 0; i < lines.length; i++) {
        if (!lines[i].startsWith("#EXT-X-STREAM-INF")) continue;
        const bw = Number(/BANDWIDTH=(\d+)/.exec(lines[i])?.[1] ?? Infinity);
        const uri = lines.slice(i + 1).find((l) => l && !l.startsWith("#"));
        if (uri && (!best || bw < best.bw)) best = { bw, uri };
    }
    if (!best) throw new VodUnavailable("재생 목록에 화질이 없음");
    const url = resolve(best.uri, masterUrl);
    return parseMedia(await getText(url, signal), url);
}

export async function planVod(videoNo: string, signal: AbortSignal): Promise<VodPlan> {
    const info = JSON.parse(await getText(`https://api.chzzk.naver.com/service/v3.1/videos/${videoNo}`, signal, { credentials: "include" }))?.content;
    if (!info) throw new VodUnavailable("영상 정보를 받지 못함");
    let master: string | null = null;
    if (info.inKey && info.videoId) {
        const mpd = await getText(`https://apis.naver.com/neonplayer/vodplay/v2/playback/${info.videoId}?key=${info.inKey}`, signal, {
            credentials: "include",
            headers: { Accept: "application/dash+xml" },
        });
        const m = /nvod:m3u="([^"]+)"/.exec(mpd);
        if (m) master = m[1].replaceAll("&amp;", "&");
    } else if (info.liveRewindPlaybackJson) {
        try {
            master = JSON.parse(info.liveRewindPlaybackJson)?.media?.find((x: { protocol?: string }) => x.protocol === "HLS")?.path ?? null;
        } catch {
            master = null;
        }
    }
    if (!master) throw new VodUnavailable("HLS 주소를 찾지 못함 (재생 권한 없음?)");
    const pl = await mediaPlaylist(master, signal);
    if (!pl.items.length) throw new VodUnavailable("재생 목록이 비어 있음");
    const isTs = /\.ts(\?|$)/.test(pl.items[0].uri);
    const units: Unit[] = [];
    let t = 0;
    let initBytes: Promise<Uint8Array> | null = null;
    if (isTs) {
        for (const item of pl.items) {
            const start = t;
            t += item.dur;
            units.push({
                index: units.length,
                start,
                end: t,
                async fetch(signal) {
                    const audio = demuxTsAudio(await getBytes(item.uri, signal));
                    if (!audio) throw new Error("no audio in segment");
                    return audio.adts;
                },
            });
        }
    } else {
        if (!pl.map) throw new VodUnavailable("지원하지 않는 세그먼트 형식");
        const map = pl.map;
        for (let i = 0; i < pl.items.length; i += FMP4_PARTS_PER_UNIT) {
            const group = pl.items.slice(i, i + FMP4_PARTS_PER_UNIT);
            const start = t;
            t += group.reduce((s, x) => s + x.dur, 0);
            units.push({
                index: units.length,
                start,
                end: t,
                async fetch(signal) {
                    initBytes ??= getBytes(map, signal);
                    const init = await initBytes.catch((e) => ((initBytes = null), Promise.reject(e)));
                    const parts: Uint8Array[] = [init];
                    for (const g of group) parts.push(await getBytes(g.uri, signal));
                    const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
                    let o = 0;
                    for (const p of parts) (out.set(p, o), (o += p.length));
                    return out;
                },
            });
        }
    }
    logger.info("vod planned {videoNo} {kind} {units} {covered} {duration}", { videoNo, kind: isTs ? "ts" : "fmp4", units: units.length, covered: t, duration: info.duration, playlist: bare(pl.url) });
    return { videoNo, kind: isTs ? "ts" : "fmp4", duration: Number(info.duration) || t, covered: t, units, playlist: bare(pl.url) };
}

// ---- decode ----------------------------------------------------------------
let offline: OfflineAudioContext | null = null;
async function decodeToPcm(bytes: Uint8Array): Promise<Float32Array> {
    offline ??= new OfflineAudioContext(1, 1, SR);
    // decodeAudioData detaches its input, and also resamples to the context's 16 kHz.
    const buf = await offline.decodeAudioData(bytes.slice().buffer);
    if (buf.numberOfChannels === 1) return buf.getChannelData(0).slice();
    const out = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) {
        const ch = buf.getChannelData(c);
        for (let i = 0; i < out.length; i++) out[i] += ch[i] / buf.numberOfChannels;
    }
    return out;
}
const fit = (pcm: Float32Array, n: number) => {
    if (pcm.length === n) return pcm;
    const out = new Float32Array(n);
    out.set(pcm.subarray(0, n));
    return out;
};

// ---- lanes -----------------------------------------------------------------
/**
 * One analysis worker's share of the recording: it is fed units [from, to) in
 * order, of which [keepFrom, to) are its own; [from, keepFrom) is lead-in the
 * detector needs to lock on before its first own second.
 */
export interface VodLane {
    from: number;
    keepFrom: number;
    to: number;
}
/**
 * Splits the recording into `n` contiguous chunks, each preceded by about `leadS` seconds of the one before.
 * With `focusS` (the playhead) one more chunk starts at the unit holding it, so that lane reaches the playhead
 * first; the other chunk boundaries stay where they were.
 */
export function planLanes(plan: VodPlan, n: number, leadS: number, focusS = 0): VodLane[] {
    const u = plan.units.length;
    n = Math.max(1, Math.min(n, u));
    const starts: number[] = [];
    for (let i = 0; i < n; i++) starts.push(Math.floor((i * u) / n));
    if (focusS > 0 && u > 1) {
        const at = plan.units.findIndex((x) => focusS < x.end);
        const focus = at < 0 ? u - 1 : at;
        if (focus > 0 && !starts.includes(focus)) starts.push(focus);
        starts.sort((a, b) => a - b);
    }
    const lanes: VodLane[] = [];
    for (let i = 0; i < starts.length; i++) {
        const keepFrom = starts[i];
        const to = i + 1 < starts.length ? starts[i + 1] : u;
        let from = keepFrom;
        while (from > 0 && plan.units[keepFrom].start - plan.units[from - 1].start <= leadS) from--;
        lanes.push({ from, keepFrom, to });
    }
    return lanes;
}

// ---- run -------------------------------------------------------------------
/** Fetches the lanes' units interleaved (every lane gets audio early) and pushes each lane's audio in order to its sink. */
export async function runVod(plan: VodPlan, lanes: VodLane[], sinks: VodSink[], signal: AbortSignal): Promise<VodStats> {
    const t0 = performance.now();
    const n = plan.units.length;
    const L = lanes.map((lane) => ({
        lane,
        next: lane.from, // next unit to fetch
        consumed: lane.from, // units the lane's pusher has taken
        slots: new Map<number, Promise<Uint8Array | null>>(),
        resolvers: new Map<number, (v: Uint8Array | null) => void>(),
    }));
    for (const l of L)
        for (let i = l.lane.from; i < l.lane.to; i++) l.slots.set(i, new Promise((r) => l.resolvers.set(i, r)));
    const aborted = new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    aborted.catch(() => {});
    const waiting = new Set<() => void>();
    const wake = () => {
        for (const r of waiting) r();
        waiting.clear();
    };
    let bytes = 0;
    const missing: number[] = [];

    // The lane with the fewest units fetched so far that is still inside its lookahead, so no lane starves another.
    const pick = () => {
        let best: (typeof L)[number] | null = null;
        for (const l of L) {
            if (l.next >= l.lane.to || l.next - l.consumed >= LOOKAHEAD) continue;
            if (!best || l.next - l.lane.from < best.next - best.lane.from) best = l;
        }
        return best;
    };
    const fetcher = async () => {
        for (;;) {
            if (signal.aborted) return;
            if (L.every((l) => l.next >= l.lane.to)) return;
            const l = pick();
            if (!l) {
                await Promise.race([new Promise<void>((r) => waiting.add(r)), aborted]);
                continue;
            }
            const idx = l.next++;
            try {
                const data = await plan.units[idx].fetch(signal);
                bytes += data.length;
                l.resolvers.get(idx)!(data);
            } catch (error) {
                if (signal.aborted) return;
                logger.warn("vod unit missing {unit} {start} {error}", { unit: idx, start: plan.units[idx].start, error });
                l.resolvers.get(idx)!(null);
            }
        }
    };
    const fetchers = Array.from({ length: Math.min(CONCURRENCY, n) }, fetcher);
    fetchers.forEach((w) => w.catch(() => {}));

    let pushedTotal = 0;
    const pusher = async (li: number) => {
        const { lane, slots } = L[li];
        const sink = sinks[li];
        let pushed = 0; // seconds pushed since the last reset
        let tail: Uint8Array | null = null; // last ADTS frame of the previous unit, to warm the decoder
        for (let i = lane.from; i < lane.to; i++) {
            const data = await Promise.race([slots.get(i)!, aborted]);
            slots.delete(i);
            const unit = plan.units[i];
            L[li].consumed = i + 1;
            wake();
            if (!data) {
                missing.push(i);
                logger.warn("vod gap, resetting the engine {unit} {start}", { unit: i, start: unit.start });
                sink.reset();
                pushed = 0;
                tail = null;
                continue;
            }
            const total = Math.round(unit.end * SR) - Math.round(unit.start * SR);
            let pcm: Float32Array;
            try {
                if (plan.kind === "ts") {
                    // A segment decoded alone is wrong in its first AAC frame (no
                    // overlap from the one before), so the previous segment's last
                    // frame is decoded first and its output dropped.
                    const { frames, sampleRate } = splitAdts(data);
                    const decoded = await decodeToPcm(tail ? concat(tail, data) : data);
                    const drop = tail ? Math.round((1024 * SR) / sampleRate) : 0;
                    pcm = fit(decoded.subarray(drop), total);
                    const last = frames[frames.length - 1];
                    tail = last ? data.slice(last[0], last[1]) : null;
                } else pcm = fit(await decodeToPcm(data), total);
            } catch (error) {
                logger.warn("vod decode failed, resetting the engine {unit} {start} {error}", { unit: i, start: unit.start, error });
                missing.push(i);
                sink.reset();
                pushed = 0;
                tail = null;
                continue;
            }
            while (pushed - sink.processed() > MAX_AHEAD_S) await Promise.race([sleep(250, signal), aborted]);
            sink.pcm(unit.start, pcm);
            pushed += total / SR;
            if (i >= lane.keepFrom) pushedTotal += total / SR;
            sink.progress(unit.end);
        }
        sink.flush();
    };
    await Promise.all(L.map((_, i) => pusher(i)));
    const stats: VodStats = { pushedSeconds: pushedTotal, wallMs: Math.round(performance.now() - t0), units: n, missing, bytes };
    logger.info("vod pushed {pushedSeconds} {wallMs} {units} {missing} {bytes} {lanes}", { ...stats, missing: missing.length, lanes: lanes.length });
    return stats;
}

function concat(a: Uint8Array, b: Uint8Array) {
    const out = new Uint8Array(a.length + b.length);
    out.set(a, 0);
    out.set(b, a.length);
    return out;
}
