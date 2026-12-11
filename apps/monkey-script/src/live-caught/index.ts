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
import { planVod, runVod, VodUnavailable, type VodStats } from "./vod.ts";
import { workerSource } from "./worker-source.ts";

const logger = getLogger(["live-caught"]);
const KEY_LOG_LEVEL = "dev.logLevel";

type Route = { kind: "live" | "vod"; id: string };
interface Session {
    key: string;
    route: Route;
    abort: AbortController;
    worker: Worker | null;
    ready: boolean;
    segments: Segment[];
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
    const post = (s: Session, m: ToWorker, transfer: Transferable[] = []) => s.worker?.postMessage(m, transfer);
    const video = () => cbAudio.playerVideo();
    const seekTo = (t: number) => {
        const v = video();
        if (v) v.currentTime = t;
    };

    function render(s: Session) {
        if (current !== s) return;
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

    function onWorkerMessage(s: Session, m: FromWorker, onReady: () => void, onError: (e: Error) => void) {
        switch (m.type) {
            case "ready":
                s.ready = true;
                logger.info("worker ready {songs}", { songs: m.songs });
                onReady();
                break;
            case "timeline":
                s.segments = m.segments;
                s.processed = m.processed;
                render(s);
                if (m.final && s.route.kind === "vod" && !s.note) setStatus(s, null);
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

    async function boot(s: Session) {
        const { signal } = s.abort;
        setStatus(s, "곡 인식 준비 중");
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
        const url = URL.createObjectURL(new Blob([workerSource()], { type: "text/javascript" }));
        const worker = new Worker(url, { type: "module" });
        URL.revokeObjectURL(url);
        s.worker = worker;
        const ready = new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<FromWorker>) => onWorkerMessage(s, ev.data, resolve, reject);
            worker.onerror = (ev) => reject(new Error(ev.message || "worker crashed"));
        });
        const { model, dbBase, artistsUrl } = result.assets;
        const load: LoadMessage = { type: "load", model, dbBase, artistsUrl, wasmBase: WASM_BASE, logLevel: toLogLevel(GM_getValue(KEY_LOG_LEVEL)) };
        setStatus(s, "곡 인식 엔진 시작 중");
        post(s, load, [model]);
        try {
            await Promise.race([ready, new Promise<never>((_, rej) => signal.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")), { once: true }))]);
        } catch (error) {
            if (signal.aborted) return;
            setStatus(s, "곡 인식 엔진을 시작하지 못했습니다");
            logger.error("worker failed to load {error}", { error });
            return;
        }
        setStatus(s, null);
        if (s.route.kind === "vod") {
            const fallback = await vodFull(s);
            if (fallback === null || signal.aborted) return;
            s.note = fallback;
        }
        followPlayback(s);
    }

    // The whole recording; returns null when done (or aborted), or the reason
    // it could not be had.
    async function vodFull(s: Session): Promise<string | null> {
        const { signal } = s.abort;
        let plan;
        try {
            plan = await planVod(s.route.id, signal);
        } catch (error) {
            if (signal.aborted) return null;
            const reason = error instanceof VodUnavailable ? error.message : error instanceof Error ? error.message : String(error);
            logger.warn("vod audio unavailable, analysing what plays {reason}", { reason });
            return reason;
        }
        s.duration = plan.duration;
        const total = Math.ceil(plan.duration / 60);
        let stats: VodStats;
        try {
            stats = await runVod(
                plan,
                {
                    pcm: (t0, pcm) => post(s, { type: "pcm", t0, pcm }, [pcm.buffer]),
                    reset: () => {
                        post(s, { type: "reset" });
                        s.processed = 0;
                    },
                    flush: () => post(s, { type: "flush" }),
                    processed: () => s.processed,
                    progress: (sec) => setStatus(s, `분석 ${Math.min(Math.floor(sec / 60), total)}/${total}분`),
                },
                signal,
            );
        } catch (error) {
            if (signal.aborted) return null;
            logger.error("vod run failed {error}", { error });
            return error instanceof Error ? error.message : String(error);
        }
        window.dispatchEvent(new CustomEvent("cb-live-caught-vod-done", { detail: stats }));
        return null;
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
        const restart = () => {
            s.segments = [];
            s.processed = 0;
            s.captured = baseNow();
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
        const s: Session = { key, route, abort: new AbortController(), worker: null, ready: false, segments: [], processed: 0, tap: null, captured: 0, duration: 0, note: null, detach: [] };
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
