// The song detection Web Worker. Built as its own ESM bundle and inlined into
// the userscript as a string (see tsdown.config.ts). Messages are handled one
// at a time in arrival order; a timeline goes out after every 2 s hop, so the
// page's backpressure on `processed` keeps moving during fast VOD pushes.
import { configureSync, type LogRecord } from "@logtape/logtape";
import { ROOT_CATEGORY, getLogger } from "../../shared/logtape.ts";
import { createEncoder } from "../engine/encoder.ts";
import { httpSource } from "../engine/http-source.ts";
import { Lcvt1Db, parseArtists } from "../engine/lcvt1.ts";
import { Pipeline } from "../engine/pipeline.ts";
import { SAMPLE_RATE } from "../engine/cqt.ts";
import type { FromWorker, LoadMessage, TimelineMessage, ToWorker } from "../protocol.ts";

const post = (m: FromWorker) => self.postMessage(m);

function configureWorkerLogging(level: LoadMessage["logLevel"]): void {
    const render = (r: LogRecord) => r.message.map((x) => (typeof x === "string" ? x : JSON.stringify(x))).join("");
    configureSync({
        reset: true,
        sinks: {
            page: (r) => post({ type: "log", level: r.level, message: render(r), props: { ...r.properties } }),
        },
        loggers: [
            { category: ROOT_CATEGORY, sinks: ["page"], lowestLevel: level ?? "info" },
            { category: ["logtape", "meta"], sinks: ["page"], lowestLevel: "warning" },
        ],
    });
}

const logger = getLogger(["live-caught", "worker"]);
const HOP_SAMPLES = 2 * SAMPLE_RATE;
let pipeline: Pipeline | null = null;
let epoch = 0;
const timeline = async (p: Pipeline): Promise<TimelineMessage> => ({ ...(await p.timeline()), epoch });
const yieldTurn = () => new Promise<void>((r) => setTimeout(r, 0));

async function load(m: LoadMessage): Promise<void> {
    configureWorkerLogging(m.logLevel);
    const t0 = performance.now();
    const [encoder, db, artists] = await Promise.all([
        createEncoder(m.model, m.wasmBase),
        Lcvt1Db.open(httpSource(m.dbBase)),
        fetch(m.artistsUrl).then(async (r) => {
            if (!r.ok) throw new Error(`artists: HTTP ${r.status}`);
            return parseArtists(await r.text());
        }),
    ]);
    pipeline = new Pipeline({ db, encoder, artists });
    logger.info`loaded ${db.songs} songs in ${Math.round(performance.now() - t0)} ms`;
    post({ type: "ready", songs: db.songs });
}

async function pushPcm(pcm: Float32Array): Promise<void> {
    const p = pipeline;
    if (!p) throw new Error("pcm before load");
    for (let at = 0; at < pcm.length; at += HOP_SAMPLES) {
        await p.push(pcm.subarray(at, at + HOP_SAMPLES));
        post(await timeline(p));
        await yieldTurn();
    }
}

let queue: Promise<void> = Promise.resolve();
self.onmessage = (ev: MessageEvent<ToWorker>) => {
    const m = ev.data;
    queue = queue
        .then(async () => {
            switch (m.type) {
                case "load":
                    return load(m);
                case "pcm":
                    return pushPcm(m.pcm);
                case "reset":
                    epoch++;
                    pipeline?.reset();
                    return;
                case "flush": {
                    if (!pipeline) return;
                    await pipeline.flush();
                    post(await timeline(pipeline));
                    return;
                }
            }
        })
        .catch((e: unknown) => {
            logger.error`${m.type} failed: ${e}`;
            post({ type: "error", message: e instanceof Error ? e.message : String(e) });
        });
};
