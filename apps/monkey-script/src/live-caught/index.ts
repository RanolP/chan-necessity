// Song detection ("곡 자동 인식"): which song the streamer is singing, live
// and on VODs, with live-caught v0.7.2 running on the CPU in a worker. Off
// by default (the player's settings menu, menu.ts). Only observes: it reads the audio the page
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
import { loadAssets, WASM_BASE, type Assets } from "./assets.ts";
import { createTap, type Tap } from "./live.ts";
import { dispatchNowPlaying, posOf, songOf } from "./now-playing.ts";
import type { FromWorker, LoadMessage, Segment, ToWorker } from "./protocol.ts";
import { isEnabled, SETTING_EVENT } from "./setting.ts";
import { createUi, segmentLabel } from "./ui.ts";
import { shift, stitch, type LaneTimeline } from "./stitch.ts";
import { planChunks, planVod, runVod, VodUnavailable, type VodChunk, type VodPlan, type VodSink, type VodStats } from "./vod.ts";
import { alignWorkerSource, gpuWorkerSource, workerSource } from "./worker-source.ts";
import type { AlignIn, AlignOut } from "./worker/align.ts";
import type { GpuIn, GpuOut } from "./worker/gpu.ts";

const logger = getLogger(["live-caught"]);
const KEY_LOG_LEVEL = "dev.logLevel";
const KEY_LANES = "dev.lanes";
const KEY_NO_GPU_ALIGN = "dev.noGpuAlign";

/** Seconds of the chunk before a worker's own that it analyses too, so a song in progress is locked before the chunk starts. */
const LEAD_S = 60;
/** What one worker is assumed to manage in the browser (x realtime), and how long a whole VOD should take. */
const ASSUMED_SPEED = 20;
const TARGET_S = 45;
const MIN_CHUNK_S = 300;
/** A VOD is cut on a fixed grid of this many seconds of media time, so its timeline does not depend on the machine or the playhead. */
const CHUNK_S = 600;
/** The playhead's preview serves the chip until its real chunk has analysed this far past the playhead. */
const PREVIEW_HANDOVER_S = 30;
/** Lanes beyond this add contention, not throughput (measured knee on 12 physical cores). */
const MAX_LANES = 14;

/** One chunk's analysis on a worker: its timeline, and the epoch of the worker's reset that started (or last restarted) it. */
interface ChunkRec {
    tl: LaneTimeline;
    epoch: number;
    final: boolean;
    processed: number;
    /** Only shows the playhead's song until its chunk is there; never part of the stitched timeline. */
    preview: boolean;
}
const newRec = (keepStart: number, keepEnd: number, epoch: number, preview = false): ChunkRec => ({ tl: { origin: 0, keepStart, keepEnd, segments: [], frozen: [] }, epoch, final: false, processed: 0, preview });

/** One analysis worker and the timelines it has reported (one per chunk it analysed). */
interface Lane {
    worker: Worker;
    ready: boolean;
    /** Resets issued to the worker; its timelines of an older epoch are stale. */
    epoch: number;
    /** The chunk being analysed (the last of `chunks`). */
    cur: ChunkRec;
    chunks: ChunkRec[];
    /** A chunk has begun: `chunks` no longer holds the placeholder. */
    used: boolean;
    /** The VOD run has no more chunks for this lane. */
    closed: boolean;
    /** The next pcm starts a new stretch (the first, or after a reset): its t0 becomes the origin. */
    needOrigin: boolean;
    processed: number;
    final: boolean;
    /** The worker crashed or failed after it was ready: its stretch of the VOD is incomplete. */
    failed: boolean;
}

type Route = { kind: "live" | "vod"; id: string };
interface Session {
    key: string;
    route: Route;
    abort: AbortController;
    /** The first lane's worker: the one live (and the fallback) feeds. */
    worker: Worker | null;
    lanes: Lane[];
    /** The VOD's GPU encoder worker, when its lanes use one. */
    gpu: Worker | null;
    /** The VOD's GPU alignment worker: lanes replay the tracker over its Stage-2 tables. */
    align: Worker | null;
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
    /** `performance.now()` when it got there. */
    capturedAt: number;
    duration: number;
    /** Where the viewer was as the VOD opened. */
    focusS: number;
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
            s.segments = stitch(s.lanes.flatMap((l) => l.chunks.filter((c) => !c.preview).map((c) => c.tl)).sort((a, b) => a.keepStart - b.keepStart));
            s.stale = false;
        }
        // The timeline's tail is a few seconds of not_singing until more audio
        // settles it, so a song that ended within 10 s still counts as current.
        if (s.route.kind === "live") {
            const seg = s.segments.findLast((seg) => seg.label !== "not_singing" && seg.end_s >= s.processed - 10);
            ui.label(segmentLabel(seg, s.captured));
            // The lyrics overlay (src/lyrics/) follows this; `pos` is where in
            // the reference recording the capture second `at` is.
            dispatchNowPlaying({ route: "live", song: songOf(seg), pos: posOf(seg, s.captured), at: s.captured, atMono: s.capturedAt });
        }
        if (s.route.kind === "vod") {
            const t = video()?.currentTime ?? 0;
            const seg = previewAt(s, t) ?? s.segments.find((seg) => seg.start_s <= t && t < seg.end_s);
            ui.label(segmentLabel(seg, t));
            dispatchNowPlaying({ route: "vod", song: songOf(seg), pos: posOf(seg, t), at: t, atMono: performance.now() });
            const d = s.duration || video()?.duration || 0;
            ui.marks(s.segments, Number.isFinite(d) ? d : 0, seekTo);
        }
    }
    /** The playhead's song from its preview, while the chunk that holds the playhead has not yet got past it. */
    function previewAt(s: Session, t: number): Segment | undefined {
        const recs = s.lanes.flatMap((l) => l.chunks);
        const pv = recs.find((c) => c.preview);
        if (!pv || !s.focusS) return undefined;
        const home = recs.find((c) => !c.preview && c.tl.keepStart <= s.focusS && s.focusS < c.tl.keepEnd);
        if (home && (home.final || home.tl.origin + home.processed >= s.focusS + PREVIEW_HANDOVER_S)) return undefined;
        return pv.tl.segments.map((x) => shift(x, pv.tl.origin)).find((seg) => seg.start_s <= t && t < seg.end_s);
    }
    const setStatus = (s: Session, text: string | null) => current === s && ui.status(text);

    /** A lane that fails after it was ready will send no more: it counts as final so that the VOD run ends. */
    function failLane(lane: Lane, onFinal: () => void) {
        lane.failed = true;
        lane.final = true;
        onFinal();
    }
    /** A lane is final once the run has no more chunks for it and every chunk it took has flushed. */
    function settle(lane: Lane, onFinal: () => void) {
        if (lane.final || !lane.closed || !lane.chunks.every((c) => c.final)) return;
        lane.final = true;
        onFinal();
    }

    function onWorkerMessage(s: Session, lane: Lane, m: FromWorker, onReady: () => void, onError: (e: Error) => void, onFinal: () => void) {
        switch (m.type) {
            case "ready":
                lane.ready = true;
                logger.info("worker ready {songs}", { songs: m.songs });
                onReady();
                break;
            case "timeline": {
                const rec = lane.chunks.find((c) => c.epoch === m.epoch);
                if (!rec) break; // audio from before a reset
                rec.tl.segments = m.segments;
                rec.processed = m.processed;
                if (rec === lane.cur) lane.processed = m.processed;
                s.stale = true;
                if (s.lanes.length === 1) s.processed = m.processed;
                // a VOD is drawn by the one-second clock; live shows each timeline at once
                if (s.route.kind === "live" || m.final) render(s);
                if (m.final) {
                    rec.final = true;
                    settle(lane, onFinal);
                }
                break;
            }
            case "error":
                logger.error("worker error {message}", { message: m.message });
                if (lane.ready) failLane(lane, onFinal);
                else onError(new Error(m.message));
                break;
            case "log":
                logger[m.level](m.message, m.props ?? {});
                break;
        }
    }

    /** Starts one analysis worker; resolves when it has loaded the model and the DB. */
    function spawnLane(s: Session, assets: Assets, gpuPort: MessagePort | null, alignPort: MessagePort | null, onFinal: () => void): { lane: Lane; ready: Promise<void> } {
        const { signal } = s.abort;
        const url = URL.createObjectURL(new Blob([workerSource()], { type: "text/javascript" }));
        const worker = new Worker(url, { type: "module" });
        URL.revokeObjectURL(url);
        const cur = newRec(0, Infinity, 0);
        const lane: Lane = { worker, ready: false, epoch: 0, cur, chunks: [cur], used: false, closed: false, needOrigin: true, processed: 0, final: false, failed: false };
        const ready = new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<FromWorker>) => onWorkerMessage(s, lane, ev.data, resolve, reject, onFinal);
            worker.onerror = (ev) => {
                if (lane.ready) failLane(lane, onFinal);
                else reject(new Error(ev.message || "worker crashed"));
            };
        });
        // a wasm lane gets its own copy of the model; a GPU lane gets a port to the GPU worker instead
        const load: LoadMessage = { type: "load", ...(gpuPort ? { gpuPort } : { model: assets.model.slice(0) }), ...(alignPort ? { alignPort } : {}), dbBase: assets.dbBase, artistsUrl: assets.artistsUrl, wasmBase: WASM_BASE, logLevel: toLogLevel(GM_getValue(KEY_LOG_LEVEL)) };
        worker.postMessage(load satisfies ToWorker, [...(gpuPort ? [gpuPort] : []), ...(alignPort ? [alignPort] : [])]);
        void signal;
        return { lane, ready };
    }

    /** Whether this browser can run the fp16 model on WebGPU (an adapter with shader-f16). */
    async function gpuUsable(): Promise<boolean> {
        try {
            const adapter = await navigator.gpu?.requestAdapter();
            return !!adapter && adapter.features.has("shader-f16");
        } catch {
            return false;
        }
    }

    /** Starts the GPU encoder worker; resolves when its session exists. */
    function startGpuWorker(s: Session, model: ArrayBuffer): Promise<void> {
        const url = URL.createObjectURL(new Blob([gpuWorkerSource()], { type: "text/javascript" }));
        const worker = new Worker(url, { type: "module" });
        URL.revokeObjectURL(url);
        s.gpu = worker;
        return new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<GpuOut>) => {
                if (ev.data.type === "ready") {
                    logger.info("gpu encoder ready on {adapter}", { adapter: ev.data.adapter });
                    resolve();
                } else reject(new Error(ev.data.message));
            };
            worker.onerror = (ev) => reject(new Error(ev.message || "gpu worker crashed"));
            worker.postMessage({ type: "init", model, wasmBase: WASM_BASE } satisfies GpuIn, [model]);
        });
    }

    /** Starts the GPU alignment worker; resolves when its device and the DB are ready. */
    function startAlignWorker(s: Session, dbBase: string): Promise<void> {
        const url = URL.createObjectURL(new Blob([alignWorkerSource()], { type: "text/javascript" }));
        const worker = new Worker(url, { type: "module" });
        URL.revokeObjectURL(url);
        s.align = worker;
        return new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<AlignOut>) => {
                const m = ev.data;
                if (m.type === "ready") {
                    logger.info("gpu aligner ready on {adapter} ({limits})", { adapter: m.adapter, limits: m.limits });
                    resolve();
                } else {
                    // after ready the worker answers each request itself (an error reply makes the lane align on the CPU)
                    logger.warn("gpu aligner failed {message}", { message: m.message });
                    reject(new Error(m.message));
                }
            };
            worker.onerror = (ev) => reject(new Error(ev.message || "align worker crashed"));
            worker.postMessage({ type: "init", dbBase } satisfies AlignIn);
        });
    }

    /** How many workers a recording of `duration` seconds gets. */
    function laneCount(duration: number): number {
        // the workers share the chunks of the grid; the count changes how fast the VOD is done, not what is found
        const forced = Number(GM_getValue(KEY_LANES));
        if (Number.isInteger(forced) && forced > 0) return forced;
        const cores = Math.max(1, (navigator.hardwareConcurrency || 4) - 2);
        const need = Math.ceil(duration / (TARGET_S * ASSUMED_SPEED));
        return Math.max(1, Math.min(cores, MAX_LANES, need, Math.floor(duration / MIN_CHUNK_S)));
    }

    /** Where the viewer is in the VOD as it opens: the player's time, else the `t` of the page's URL. */
    function startPosition(): number {
        const t = video()?.currentTime || Number(new URLSearchParams(location.search).get("t"));
        return Number.isFinite(t) && t > 0 ? t : 0;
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
        const progress = (name: string, loaded: number, total: number) => {
            const mb = (n: number) => (n / 1048576).toFixed(n > 1048576 * 10 ? 0 : 1);
            setStatus(s, total ? `곡 인식 자료 받는 중 (${name} ${mb(loaded)}/${mb(total)}MB)` : `곡 인식 자료 받는 중 (${name} ${mb(loaded)}MB)`);
        };
        // a VOD's encoder runs on the GPU when the browser has one; live (and everything else) on wasm
        let onGpu = s.route.kind === "vod" && (await gpuUsable());
        let result = await loadAssets(progress, signal, onGpu);
        if (signal.aborted) return;
        if ("error" in result) {
            setStatus(s, result.modelMissing ? "곡 인식 모델을 아직 받을 수 없습니다" : "곡 인식 자료를 받지 못했습니다");
            logger.warn("assets unavailable {error}", { error: result.error });
            return;
        }
        const outcome = await planned;
        if (signal.aborted) return;
        const plan = outcome && "plan" in outcome ? outcome.plan : null;
        // the GPU only serves a whole-VOD run; playback-following analysis needs the wasm model
        const needWasmModel = async (): Promise<boolean> => {
            result = await loadAssets(progress, signal, false);
            if (signal.aborted) return false;
            if ("error" in result) {
                setStatus(s, result.modelMissing ? "곡 인식 모델을 아직 받을 수 없습니다" : "곡 인식 자료를 받지 못했습니다");
                logger.warn("assets unavailable {error}", { error: result.error });
                return false;
            }
            return true;
        };
        if (onGpu && !plan) {
            onGpu = false;
            if (!(await needWasmModel())) return;
        }
        const laneN = plan ? laneCount(plan.duration) : 1;
        const focusS = plan ? startPosition() : 0;
        s.focusS = focusS;
        const ranges = plan ? planChunks(plan, CHUNK_S, LEAD_S, focusS, laneN > 1) : null;
        setStatus(s, "곡 인식 엔진 시작 중");
        let finals!: () => void;
        const allFinal = new Promise<void>((r) => (finals = r));
        const onFinal = () => s.lanes.every((l) => l.final) && finals();
        const launch = async (assets: Assets, gpuModel: ArrayBuffer | null): Promise<void> => {
            const gpuReady = gpuModel ? startGpuWorker(s, gpuModel) : null;
            // the lanes replay the tracker over GPU alignment tables; without them they align on the CPU
            if (gpuModel && plan && !GM_getValue(KEY_NO_GPU_ALIGN)) {
                await startAlignWorker(s, assets.dbBase).catch((error) => {
                    logger.warn("gpu aligner unavailable, lanes align on the CPU {error}", { error });
                    s.align?.terminate();
                    s.align = null;
                });
            }
            const spawned = Array.from({ length: ranges ? Math.min(laneN, ranges.length) : 1 }, () => {
                let port: MessagePort | null = null;
                if (s.gpu) {
                    const ch = new MessageChannel();
                    s.gpu.postMessage({ type: "port", port: ch.port1 } satisfies GpuIn, [ch.port1]);
                    port = ch.port2;
                }
                let alignPort: MessagePort | null = null;
                if (s.align) {
                    const ch = new MessageChannel();
                    s.align.postMessage({ type: "port", port: ch.port1 } satisfies AlignIn, [ch.port1]);
                    alignPort = ch.port2;
                }
                return spawnLane(s, assets, port, alignPort, onFinal);
            });
            s.lanes = spawned.map((x) => x.lane);
            s.worker = s.lanes[0].worker;
            await Promise.race([
                Promise.all([...spawned.map((x) => x.ready), gpuReady]),
                new Promise<never>((_, rej) => signal.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")), { once: true })),
            ]);
        };
        try {
            try {
                await launch(result.assets, onGpu ? result.assets.model : null);
            } catch (error) {
                if (signal.aborted || !onGpu) throw error;
                // no usable GPU after all: every lane runs the wasm encoder
                logger.warn("gpu encoder unavailable, lanes run wasm {error}", { error });
                for (const l of s.lanes) l.worker.terminate();
                s.gpu?.terminate();
                s.gpu = null;
                s.align?.terminate();
                s.align = null;
                onGpu = false;
                if (!(await needWasmModel())) return;
                await launch(result.assets, null);
            }
        } catch (error) {
            if (signal.aborted) return;
            setStatus(s, "곡 인식 엔진을 시작하지 못했습니다");
            logger.error("worker failed to load {error}", { error });
            return;
        }
        s.ready = true;
        setStatus(s, null);
        if (plan && ranges) {
            const fallback = await vodFull(s, plan, ranges, allFinal, onFinal);
            if (fallback === null || signal.aborted) return;
            s.note = fallback;
            if (onGpu) {
                // the GPU lanes have no wasm model, and following playback needs one: lane 0 starts over on wasm
                for (const l of s.lanes) l.worker.terminate();
                s.lanes = [];
                if (!(await needWasmModel())) return;
                const sp = spawnLane(s, result.assets, null, null, onFinal);
                s.lanes = [sp.lane];
                s.worker = sp.lane.worker;
                try {
                    await sp.ready;
                } catch (error) {
                    if (signal.aborted) return;
                    setStatus(s, "곡 인식 엔진을 시작하지 못했습니다");
                    logger.error("worker failed to load {error}", { error });
                    return;
                }
            }
        } else if (outcome && "reason" in outcome) s.note = outcome.reason;
        followPlayback(s);
    }

    // The whole recording, split over the session's workers; returns null when
    // done (or aborted), or the reason it could not be had.
    async function vodFull(s: Session, plan: VodPlan, chunks: VodChunk[], allFinal: Promise<void>, onFinal: () => void): Promise<string | null> {
        const { signal } = s.abort;
        s.duration = plan.duration;
        const total = Math.ceil(plan.duration / 60);
        const own = chunks.map((r) => plan.units[r.to - 1].end - plan.units[r.keepFrom].start);
        const done = chunks.map(() => 0);
        let lastStatus = 0;
        let stats: VodStats;
        try {
            stats = await runVod(
                plan,
                chunks,
                s.lanes.map((lane) => {
                    let ci = 0;
                    return {
                        begin: (chunk) => {
                            const c = chunks[chunk]!;
                            ci = chunk;
                            if (!lane.used) (lane.chunks = []), (lane.used = true);
                            lane.epoch++;
                            lane.processed = 0;
                            lane.needOrigin = true;
                            lane.cur = newRec(plan.units[c.keepFrom].start, c.to >= plan.units.length ? Infinity : plan.units[c.to].start, lane.epoch, !!c.preview);
                            lane.chunks.push(lane.cur);
                            s.stale = true;
                            post(s, { type: "reset" }, [], lane);
                        },
                        pcm: (t0, pcm) => {
                            if (lane.needOrigin) {
                                lane.cur.tl.origin = t0;
                                lane.needOrigin = false;
                            }
                            post(s, { type: "pcm", t0, pcm }, [pcm.buffer], lane);
                        },
                        reset: () => {
                            // what the worker has found so far stays; it starts over from the next audio
                            lane.cur.tl.frozen.push(...lane.cur.tl.segments.map((x) => shift(x, lane.cur.tl.origin)));
                            lane.cur.tl.segments = [];
                            lane.needOrigin = true;
                            lane.epoch++;
                            lane.cur.epoch = lane.epoch;
                            lane.processed = 0;
                            s.stale = true;
                            post(s, { type: "reset" }, [], lane);
                        },
                        flush: () => post(s, { type: "flush" }, [], lane),
                        // a failed lane sends nothing more: it must not hold the page's read-ahead back
                        processed: () => (lane.failed ? Infinity : lane.processed),
                        progress: (sec) => {
                            if (chunks[ci]!.preview) return;
                            done[ci] = Math.max(0, Math.min(own[ci]!, sec - plan.units[chunks[ci]!.keepFrom].start));
                            const now = performance.now();
                            if (now - lastStatus < 250) return;
                            lastStatus = now;
                            setStatus(s, `분석 ${Math.min(Math.floor(done.reduce((x, y) => x + y, 0) / 60), total)}/${total}분`);
                        },
                    } satisfies VodSink;
                }),
                signal,
            );
        } catch (error) {
            if (signal.aborted) return null;
            logger.error("vod run failed {error}", { error });
            dropExtraLanes(s);
            releaseGpu(s);
            return error instanceof Error ? error.message : String(error);
        }
        // no more chunks: a lane is final once what it took has flushed
        for (const l of s.lanes) {
            l.closed = true;
            settle(l, onFinal);
        }
        setStatus(s, `분석 마무리 중 (${total}분)`);
        await Promise.race([allFinal, new Promise<never>((_, rej) => signal.addEventListener("abort", () => rej(signal.reason), { once: true }))]).catch(() => {});
        if (signal.aborted) return null;
        // the lanes are final: the GPU workers (and their memory pool) are no longer needed
        releaseGpu(s);
        if (s.lanes.some((l) => l.failed)) {
            logger.error("a lane failed, the VOD is incomplete");
            dropExtraLanes(s);
            return "분석 중 오류";
        }
        // the previews have served: what is shown from here is the stitched grid alone
        for (const l of s.lanes) l.chunks = l.chunks.filter((c) => !c.preview);
        s.stale = true;
        render(s);
        setStatus(s, null);
        window.dispatchEvent(new CustomEvent("cb-live-caught-vod-done", { detail: { ...stats, lanes: s.lanes.length, sinceStartMs: Math.round(performance.now() - s.startedAt) } }));
        return null;
    }

    /** Ends the GPU encoder and align workers, which frees the align worker's reference pool. */
    function releaseGpu(s: Session) {
        if (s.gpu || s.align) logger.info("gpu workers released");
        s.gpu?.terminate();
        s.gpu = null;
        s.align?.terminate();
        s.align = null;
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
                s.capturedAt = performance.now();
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
            s.capturedAt = performance.now();
            lane.epoch++;
            lane.cur = newRec(0, Infinity, lane.epoch);
            lane.chunks = [lane.cur];
            s.stale = false;
            post(s, { type: "reset", live: true });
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
        s.gpu?.terminate();
        s.align?.terminate();
        s.tap?.stop();
        for (const d of s.detach) d();
        ui.clear();
        dispatchNowPlaying({ route: s.route.kind, song: null, pos: 0, at: 0, atMono: performance.now() });
        logger.info("stopped {key}", { key: s.key });
    }

    function tick() {
        const route = isEnabled() && cbSplit.sttHere() && cbSplit.columns() === 1 ? routeOf() : null;
        const key = route ? `${route.kind}:${route.id}` : null;
        if (current?.key === key) return;
        stop();
        if (!route || !key) return;
        const s: Session = { focusS: 0, key, route, abort: new AbortController(), worker: null, lanes: [], ready: false, stale: false, startedAt: performance.now(), segments: [], processed: 0, tap: null, captured: 0, capturedAt: 0, duration: 0, note: null, detach: [], gpu: null, align: null };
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
