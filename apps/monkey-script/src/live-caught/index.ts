// Song detection ("곡 자동 인식"): which song the streamer is singing, live
// and on VODs, with live-caught v0.7.0 running on the CPU in a worker. Off
// by default (settings panel). Only observes: it reads the audio the page
// already plays or the public HLS the player itself fetches, and never posts.
//
// It reports only the song's name and the current position in it, as a chip
// at the bottom of the video; no lyric timing.
//
//   live  /live/<id>   realtime PCM from the shared capture bus -> worker;
//                      the chip shows the latest segment's song.
//   VOD   /video/<no>  the whole recording's audio is fetched in the
//                      background and pushed in media-time order (vod.ts);
//                      the chip shows the song at the playhead, and songs
//                      appear as marks on the seek bar, a click seeks.
//                      If the full audio cannot be fetched, it falls back to
//                      analysing what plays, and says why.
//
// Split view: every top-level /live/<id> page is the split host with the
// player in a column iframe (`cbSplit.frame`), so a single watched channel
// IS a column. It runs only while that column is alone on screen
// (`cbSplit.columns() === 1`); adding a second column turns it off.
import { cbAudio } from "../shared/audio.ts";
import { getLogger } from "../shared/logtape.ts";
import { toLogLevel } from "../shared/logtape.ts";
import { cbSplit } from "../shared/split-context.ts";
import { loadAssets, WASM_BASE } from "./assets.ts";
import { createTap, type Tap } from "./live.ts";
import type { FromWorker, LoadMessage, Segment, ToWorker } from "./protocol.ts";
import { isEnabled, SETTING_EVENT } from "./setting.ts";
import { createUi, segmentLabel } from "./ui.ts";
import { shift, stitch, type LaneTimeline } from "./stitch.ts";
import { planLanes, planVod, runVod, VodUnavailable, type VodPlan, type VodStats } from "./vod.ts";
import { workerSource } from "./worker-source.ts";

const logger = getLogger(["live-caught"]);
const KEY_LOG_LEVEL = "dev.logLevel";

/** Seconds of the chunk before a worker's own that it analyses too, so a song in progress is locked before the chunk starts. */
const LEAD_S = 60;
/** What one worker is assumed to manage in the browser (x realtime), and how long a whole VOD should take. */
const ASSUMED_SPEED = 20;
const TARGET_S = 45;
const MIN_CHUNK_S = 300;
/** Lanes beyond this add contention, not throughput (measured knee on 12 physical cores). */
const MAX_LANES = 14;

/** One analysis worker and the timeline it has reported. */
interface Lane {
    worker: Worker;
    ready: boolean;
    /** Resets issued to the worker; its timelines of an older epoch are stale. */
    epoch: number;
    tl: LaneTimeline;
    /** The next pcm starts a new stretch (the first, or after a reset): its t0 becomes the origin. */
    needOrigin: boolean;
    processed: number;
    final: boolean;
}

type Route = { kind: "live" | "vod"; id: string };
interface Session {
    key: string;
    route: Route;
    abort: AbortController;
    /** The first lane's worker: the one live (and the fallback) feeds. */
    worker: Worker | null;
    lanes: Lane[];
    ready: boolean;
    segments: Segment[];
    /** The lanes' timelines changed since `segments` was stitched. */
    stale: boolean;
    startedAt: number;
    /** Seconds the worker has processed since its last reset. */
    processed: number;
    tap: Tap | null;
    /** Capture second the realtime tap has reached (live). */
    captured: number;
    duration: number;
    note: string | null;
    detach: (() => void)[];
}

function routeOf(): Route | null {
    const live = /^\/live\/([0-9a-f]{32})/i.exec(location.pathname);
    if (live) return { kind: "live", id: live[1] };
    const vod = /^\/video\/(\d+)/.exec(location.pathname);
    if (vod) return { kind: "vod", id: vod[1] };
    return null;
}

{
    const ui = createUi();
    let current: Session | null = null;
    const post = (s: Session, m: ToWorker, transfer: Transferable[] = [], lane?: Lane) => (lane?.worker ?? s.worker)?.postMessage(m, transfer);
    const video = () => cbAudio.playerVideo();
    const seekTo = (t: number) => {
        const v = video();
        if (v) v.currentTime = t;
    };

    function render(s: Session) {
        if (current !== s) return;
        if (s.stale) {
            s.segments = stitch(s.lanes.map((l) => l.tl));
            s.stale = false;
        }
        // The timeline's tail is a few seconds of not_singing until more audio
        // settles it, so a song that ended within 10 s still counts as current.
        if (s.route.kind === "live") ui.label(segmentLabel(s.segments.findLast((seg) => seg.label !== "not_singing" && seg.end_s >= s.processed - 10), s.captured));
        if (s.route.kind === "vod") {
            const t = video()?.currentTime ?? 0;
            ui.label(segmentLabel(s.segments.find((seg) => seg.start_s <= t && t < seg.end_s), t));
            const d = s.duration || video()?.duration || 0;
            ui.marks(s.segments, Number.isFinite(d) ? d : 0, seekTo);
        }
    }
    const setStatus = (s: Session, text: string | null) => current === s && ui.status(text);

    function onWorkerMessage(s: Session, lane: Lane, m: FromWorker, onReady: () => void, onError: (e: Error) => void, onFinal: () => void) {
        switch (m.type) {
            case "ready":
                lane.ready = true;
                logger.info("worker ready {songs}", { songs: m.songs });
                onReady();
                break;
            case "timeline":
                if (m.epoch !== lane.epoch) break; // audio from before a reset
                lane.tl.segments = m.segments;
                lane.processed = m.processed;
                s.stale = true;
                if (s.lanes.length === 1) s.processed = m.processed;
                // a VOD is drawn by the one-second clock; live shows each timeline at once
                if (s.route.kind === "live" || m.final) render(s);
                if (m.final) {
                    lane.final = true;
                    onFinal();
                }
                break;
            case "error":
                logger.error("worker error {message}", { message: m.message });
                onError(new Error(m.message));
                break;
            case "log":
                logger[m.level](m.message, m.props ?? {});
                break;
        }
    }

    /** Starts one analysis worker; resolves when it has loaded the model and the DB. */
    function spawnLane(s: Session, assets: { model: ArrayBuffer; dbBase: string; artistsUrl: string }, keepStart: number, keepEnd: number, onFinal: () => void): { lane: Lane; ready: Promise<void> } {
        const { signal } = s.abort;
        const url = URL.createObjectURL(new Blob([workerSource()], { type: "text/javascript" }));
        const worker = new Worker(url, { type: "module" });
        URL.revokeObjectURL(url);
        const lane: Lane = { worker, ready: false, epoch: 0, tl: { origin: 0, keepStart, keepEnd, segments: [], frozen: [] }, needOrigin: true, processed: 0, final: false };
        const ready = new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<FromWorker>) => onWorkerMessage(s, lane, ev.data, resolve, reject, onFinal);
            worker.onerror = (ev) => reject(new Error(ev.message || "worker crashed"));
        });
        // every worker gets its own copy of the model
        const load: LoadMessage = { type: "load", model: assets.model.slice(0), dbBase: assets.dbBase, artistsUrl: assets.artistsUrl, wasmBase: WASM_BASE, logLevel: toLogLevel(GM_getValue(KEY_LOG_LEVEL)) };
        worker.postMessage(load satisfies ToWorker);
        void signal;
        return { lane, ready };
    }

    /** How many workers a recording of `duration` seconds gets. */
    function laneCount(duration: number): number {
        const cores = Math.max(1, (navigator.hardwareConcurrency || 4) - 2);
        const need = Math.ceil(duration / (TARGET_S * ASSUMED_SPEED));
        return Math.max(1, Math.min(cores, MAX_LANES, need, Math.floor(duration / MIN_CHUNK_S)));
    }

    async function boot(s: Session) {
        const { signal } = s.abort;
        setStatus(s, "곡 인식 준비 중");
        // the VOD's playlist is read while the model and the engine load
        const planned: Promise<{ plan: VodPlan } | { reason: string } | null> =
            s.route.kind === "vod"
                ? planVod(s.route.id, signal).then(
                      (plan) => ({ plan }),
                      (error) => {
                          if (signal.aborted) return null;
                          const reason = error instanceof VodUnavailable ? error.message : error instanceof Error ? error.message : String(error);
                          logger.warn("vod audio unavailable, analysing what plays {reason}", { reason });
                          return { reason };
                      },
                  )
                : Promise.resolve(null);
        const result = await loadAssets((name, loaded, total) => {
            const mb = (n: number) => (n / 1048576).toFixed(n > 1048576 * 10 ? 0 : 1);
            setStatus(s, total ? `곡 인식 자료 받는 중 (${name} ${mb(loaded)}/${mb(total)}MB)` : `곡 인식 자료 받는 중 (${name} ${mb(loaded)}MB)`);
        }, signal);
        if (signal.aborted) return;
        if ("error" in result) {
            setStatus(s, result.modelMissing ? "곡 인식 모델을 아직 받을 수 없습니다" : "곡 인식 자료를 받지 못했습니다");
            logger.warn("assets unavailable {error}", { error: result.error });
            return;
        }
        const outcome = await planned;
        if (signal.aborted) return;
        const plan = outcome && "plan" in outcome ? outcome.plan : null;
        const ranges = plan ? planLanes(plan, laneCount(plan.duration), LEAD_S) : null;
        setStatus(s, "곡 인식 엔진 시작 중");
        let finals!: () => void;
        const allFinal = new Promise<void>((r) => (finals = r));
        const onFinal = () => s.lanes.every((l) => l.final) && finals();
        const spawned = (ranges ?? [null]).map((r) =>
            spawnLane(s, result.assets, r && plan ? plan.units[r.keepFrom].start : 0, r && plan ? (r.to >= plan.units.length ? Infinity : plan.units[r.to].start) : Infinity, onFinal),
        );
        s.lanes = spawned.map((x) => x.lane);
        s.worker = s.lanes[0].worker;
        try {
            await Promise.race([Promise.all(spawned.map((x) => x.ready)), new Promise<never>((_, rej) => signal.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")), { once: true }))]);
        } catch (error) {
            if (signal.aborted) return;
            setStatus(s, "곡 인식 엔진을 시작하지 못했습니다");
            logger.error("worker failed to load {error}", { error });
            return;
        }
        s.ready = true;
        setStatus(s, null);
        if (plan && ranges) {
            const fallback = await vodFull(s, plan, ranges, allFinal);
            if (fallback === null || signal.aborted) return;
            s.note = fallback;
        } else if (outcome && "reason" in outcome) s.note = outcome.reason;
        followPlayback(s);
    }

    // The whole recording, split over the session's workers; returns null when
    // done (or aborted), or the reason it could not be had.
    async function vodFull(s: Session, plan: VodPlan, ranges: ReturnType<typeof planLanes>, allFinal: Promise<void>): Promise<string | null> {
        const { signal } = s.abort;
        s.duration = plan.duration;
        const total = Math.ceil(plan.duration / 60);
        const own = ranges.map((r) => plan.units[r.to - 1].end - plan.units[r.keepFrom].start);
        const done = ranges.map(() => 0);
        let lastStatus = 0;
        let stats: VodStats;
        try {
            stats = await runVod(
                plan,
                ranges,
                s.lanes.map((lane, i) => ({
                    pcm: (t0, pcm) => {
                        if (lane.needOrigin) {
                            lane.tl.origin = t0;
                            lane.needOrigin = false;
                        }
                        post(s, { type: "pcm", t0, pcm }, [pcm.buffer], lane);
                    },
                    reset: () => {
                        // what the worker has found so far stays; it starts over from the next audio
                        lane.tl.frozen.push(...lane.tl.segments.map((x) => shift(x, lane.tl.origin)));
                        lane.tl.segments = [];
                        lane.needOrigin = true;
                        lane.epoch++;
                        lane.processed = 0;
                        s.stale = true;
                        post(s, { type: "reset" }, [], lane);
                    },
                    flush: () => post(s, { type: "flush" }, [], lane),
                    processed: () => lane.processed,
                    progress: (sec) => {
                        done[i] = Math.max(0, Math.min(own[i], sec - plan.units[ranges[i].keepFrom].start));
                        const now = performance.now();
                        if (now - lastStatus < 250) return;
                        lastStatus = now;
                        setStatus(s, `분석 ${Math.min(Math.floor(done.reduce((x, y) => x + y, 0) / 60), total)}/${total}분`);
                    },
                })),
                signal,
            );
        } catch (error) {
            if (signal.aborted) return null;
            logger.error("vod run failed {error}", { error });
            dropExtraLanes(s);
            return error instanceof Error ? error.message : String(error);
        }
        setStatus(s, `분석 마무리 중 (${total}분)`);
        await Promise.race([allFinal, new Promise<never>((_, rej) => signal.addEventListener("abort", () => rej(signal.reason), { once: true }))]).catch(() => {});
        if (signal.aborted) return null;
        render(s);
        setStatus(s, null);
        window.dispatchEvent(new CustomEvent("cb-live-caught-vod-done", { detail: { ...stats, lanes: ranges.length, sinceStartMs: Math.round(performance.now() - s.startedAt) } }));
        return null;
    }

    // Playback-following (live, the fallback) feeds one worker.
    function dropExtraLanes(s: Session) {
        for (const l of s.lanes.slice(1)) l.worker.terminate();
        s.lanes = s.lanes.slice(0, 1);
    }

    // Live, or a VOD whose audio could not be fetched: what plays is analysed.
    function followPlayback(s: Session) {
        const { signal } = s.abort;
        const vod = s.route.kind === "vod";
        if (s.note) setStatus(s, `재생 구간만 분석 중 (${s.note})`);
        const baseNow = () => (vod ? (video()?.currentTime ?? 0) : 0);
        const tap = createTap(
            (t0, pcm) => {
                s.captured = t0 + pcm.length / 16000;
                if (s.ready) post(s, { type: "pcm", t0, pcm }, [pcm.buffer]);
            },
            () => {
                if (current !== s) return;
                if (tap.waiting) setStatus(s, "화면을 클릭하면 곡 인식을 시작합니다");
                else setStatus(s, s.note ? `재생 구간만 분석 중 (${s.note})` : null);
            },
        );
        s.tap = tap;
        dropExtraLanes(s);
        const lane = s.lanes[0];
        const restart = () => {
            s.segments = [];
            s.processed = 0;
            s.captured = baseNow();
            lane.epoch++;
            lane.tl.segments = [];
            lane.tl.frozen = [];
            lane.tl.origin = 0;
            lane.tl.keepStart = 0;
            lane.tl.keepEnd = Infinity;
            s.stale = false;
            post(s, { type: "reset" });
            tap.reset(s.captured);
            render(s);
        };
        restart();
        tap.start();
        s.detach.push(cbAudio.onVideoChange(() => restart()));
        if (vod) {
            const onSeeking = () => restart();
            let el: HTMLVideoElement | null = null;
            const hook = () => {
                const v = video();
                if (v === el) return;
                el?.removeEventListener("seeking", onSeeking);
                el = v;
                el?.addEventListener("seeking", onSeeking);
            };
            hook();
            const timer = window.setInterval(hook, 1000);
            s.detach.push(() => (clearInterval(timer), el?.removeEventListener("seeking", onSeeking)));
        }
        signal.addEventListener("abort", () => tap.stop(), { once: true });
    }

    function stop() {
        const s = current;
        if (!s) return;
        current = null;
        s.abort.abort();
        for (const l of s.lanes) l.worker.terminate();
        s.worker?.terminate();
        s.tap?.stop();
        for (const d of s.detach) d();
        ui.clear();
        logger.info("stopped {key}", { key: s.key });
    }

    function tick() {
        const route = isEnabled() && cbSplit.sttHere() && cbSplit.columns() === 1 ? routeOf() : null;
        const key = route ? `${route.kind}:${route.id}` : null;
        if (current?.key === key) return;
        stop();
        if (!route || !key) return;
        const s: Session = { key, route, abort: new AbortController(), worker: null, lanes: [], ready: false, stale: false, startedAt: performance.now(), segments: [], processed: 0, tap: null, captured: 0, duration: 0, note: null, detach: [] };
        current = s;
        ui.start();
        // The position in the song moves on its own between timelines.
        const clock = window.setInterval(() => render(s), 1000);
        s.detach.push(() => clearInterval(clock));
        logger.info("started {key}", { key });
        boot(s).catch((error) => {
            if (!s.abort.signal.aborted) logger.error("boot failed {error}", { error });
        });
    }

    window.addEventListener(SETTING_EVENT, tick);
    window.addEventListener("popstate", tick);
    setInterval(tick, 1000);
}
