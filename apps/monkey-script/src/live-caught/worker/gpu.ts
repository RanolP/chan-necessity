// The VOD's one GPU encoder. Built as its own ESM bundle (see tsdown.config.ts).
//
// Why a worker of its own and not one of the lanes: WebGPU gives every page
// one queue, so a run costs the same wherever it is issued, but it is only
// fast on a big batch (batch 1 12.9 ms/window, 64 0.34, 256 0.27). The lanes
// each hand over 4 shingles per 2 s hop; this worker merges whatever has
// queued from all lanes while the previous run was busy into one batch of up
// to MAX_BATCH windows, so the batch size follows the load with no timer. A
// dedicated worker also keeps session creation (~0.9 s) and the GPU readback
// off every lane's event loop.
import * as ort from "onnxruntime-web/webgpu";
import { EMB_DIM, SHINGLE_F, type GpuReply, type GpuRequest } from "../engine/encoder.ts";
import { N_BINS } from "../engine/cqt.ts";

const MAX_BATCH = 256;
const WINDOW = N_BINS * SHINGLE_F;

export type GpuInit = { type: "init"; model: ArrayBuffer; wasmBase: string };
export type GpuIn = GpuInit | { type: "port"; port: MessagePort };
export type GpuOut = { type: "ready"; adapter: string } | { type: "error"; message: string };

interface Item {
    port: MessagePort;
    req: GpuRequest;
}

let session: ort.InferenceSession | null = null;
const pending: Item[] = [];
let running = false;

async function pump(): Promise<void> {
    if (running || !session) return;
    running = true;
    try {
        while (pending.length) {
            const take: Item[] = [];
            let n = 0;
            while (pending.length && (take.length === 0 || n + pending[0]!.req.n <= MAX_BATCH)) {
                const it = pending.shift()!;
                take.push(it);
                n += it.req.n;
            }
            try {
                let input: Float32Array;
                if (take.length === 1) input = take[0]!.req.data;
                else {
                    input = new Float32Array(n * WINDOW);
                    let at = 0;
                    for (const it of take) {
                        input.set(it.req.data, at);
                        at += it.req.n * WINDOW;
                    }
                }
                const out = await session.run({ cqt: new ort.Tensor("float32", input, [n, 1, N_BINS, SHINGLE_F]) });
                const emb = out.embedding!.data as Float32Array;
                const p = out.singing!.data as Float32Array;
                let at = 0;
                for (const it of take) {
                    const e = emb.slice(at * EMB_DIM, (at + it.req.n) * EMB_DIM);
                    const q = p.slice(at, at + it.req.n);
                    at += it.req.n;
                    it.port.postMessage({ id: it.req.id, emb: e, p: q } satisfies GpuReply, [e.buffer, q.buffer]);
                }
            } catch (error) {
                const message = error instanceof Error ? error.message : String(error);
                for (const it of take) it.port.postMessage({ id: it.req.id, emb: new Float32Array(0), p: new Float32Array(0), error: message } satisfies GpuReply);
            }
        }
    } finally {
        running = false;
    }
}

const post = (m: GpuOut) => self.postMessage(m);

async function init(m: GpuInit): Promise<void> {
    try {
        const adapter = await navigator.gpu?.requestAdapter();
        if (!adapter) throw new Error("no WebGPU adapter");
        if (!adapter.features.has("shader-f16")) throw new Error("adapter lacks shader-f16");
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.wasmPaths = m.wasmBase;
        session = await ort.InferenceSession.create(new Uint8Array(m.model), { executionProviders: ["webgpu"] });
        post({ type: "ready", adapter: adapter.info?.description || adapter.info?.vendor || "" });
        void pump();
    } catch (error) {
        post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    }
}

self.onmessage = (ev: MessageEvent<GpuIn>) => {
    const m = ev.data;
    if (m.type === "init") void init(m);
    else {
        const { port } = m;
        port.onmessage = (e: MessageEvent<GpuRequest>) => {
            pending.push({ port, req: e.data });
            void pump();
        };
    }
};
