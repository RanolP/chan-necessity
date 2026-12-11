// Song detection ("곡 자동 인식"): which song the streamer is singing, live
// and on VODs, with live-caught v0.6.0 running on the CPU in a worker. Off
// by default (settings panel). Only observes: it reads the audio the page
// already plays or the public HLS the player itself fetches, and never posts.
//
//   live  /live/<id>   realtime PCM from the shared capture bus -> worker;
//                      the song title shows as a chip on the player.
//   VOD   /video/<no>  the whole recording's audio is fetched in the
//                      background and pushed in media-time order (vod.ts);
//                      songs appear as marks on the seek bar, a click seeks.
//                      If the full audio cannot be fetched, it falls back to
//                      analysing what plays, and says why.
//
// Split view: every top-level /live/<id> page is the split host with the
// player in a column iframe (`cbSplit.frame`), so a single watched channel
// IS a column. The first version runs in the one column that may run
// subtitles (`cbSplit.sttHere()`, data-cb-stt="1", the first column) and
// nowhere else: not in the player-less host shell, not in the other columns.
// Running in the others later means one worker in the host window shared
// through a hub the way captions does (installSttHub), and each column
// drawing its own chip in its own player.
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
        if (s.route.kind === "live") ui.label(segmentLabel(s.segments.at(-1)));
        if (s.route.kind === "vod") {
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
        const worker = new Worker(url);
        URL.revokeObjectURL(url);
        s.worker = worker;
        const ready = new Promise<void>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent<FromWorker>) => onWorkerMessage(s, ev.data, resolve, reject);
            worker.onerror = (ev) => reject(new Error(ev.message || "worker crashed"));
        });
        const { model, db, hub, works } = result.assets;
        const load: LoadMessage = { type: "load", model, db, hub, works, wasmBase: WASM_BASE, logLevel: toLogLevel(GM_getValue(KEY_LOG_LEVEL)) };
        setStatus(s, "곡 인식 엔진 시작 중");
        post(s, load, [model, db, hub]);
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
            (t0, pcm) => s.ready && post(s, { type: "pcm", t0, pcm }, [pcm.buffer]),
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
            post(s, { type: "reset" });
            tap.reset(baseNow());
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
        const route = isEnabled() && cbSplit.sttHere() ? routeOf() : null;
        const key = route ? `${route.kind}:${route.id}` : null;
        if (current?.key === key) return;
        stop();
        if (!route || !key) return;
        const s: Session = { key, route, abort: new AbortController(), worker: null, ready: false, segments: [], processed: 0, tap: null, duration: 0, note: null, detach: [] };
        current = s;
        ui.start();
        logger.info("started {key}", { key });
        boot(s).catch((error) => {
            if (!s.abort.signal.aborted) logger.error("boot failed {error}", { error });
        });
    }

    window.addEventListener(SETTING_EVENT, tick);
    window.addEventListener("popstate", tick);
    setInterval(tick, 1000);
}
