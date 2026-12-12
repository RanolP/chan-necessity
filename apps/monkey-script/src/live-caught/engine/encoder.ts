// ONNX encoder of live-caught v0.7.2 (CQT-ResNet embedding + singing head; the
// batch axis is dynamic). Live and the fallback run the INT8 file on onnxruntime-web
// WASM, one 8 s shingle per run; a VOD runs the fp16 file on WebGPU in one extra
// worker (worker/gpu.ts) that every lane reaches through `createRemoteEncoder`.
import * as ort from "onnxruntime-web";
import { N_BINS } from "./cqt.ts";

export const SHINGLE_F = 200;
export const HOP_F = 50;
export const EMB_DIM = 128;

export interface Encoded {
    /** L2-normalised embedding */
    emb: Float32Array;
    /** singing probability */
    p: number;
}

export interface Encoder {
    encode(input: Float32Array): Promise<Encoded>;
    /** Several shingles at once (each a normalised [144,200] input); results in input order. */
    encodeMany(inputs: Float32Array[]): Promise<Encoded[]>;
}

/** What a lane sends the GPU worker: `n` shingles back to back, and what it gets back. */
export interface GpuRequest {
    id: number;
    n: number;
    data: Float32Array;
}
export interface GpuReply {
    id: number;
    /** [n,128] */
    emb: Float32Array;
    /** [n] */
    p: Float32Array;
    error?: string;
}

/** An encoder that lives in another worker, reached over a MessagePort; see worker/gpu.ts. */
export function createRemoteEncoder(port: MessagePort): Encoder {
    let next = 0;
    const waiting = new Map<number, { resolve: (r: GpuReply) => void; reject: (e: Error) => void }>();
    port.onmessage = (ev: MessageEvent<GpuReply>) => {
        const w = waiting.get(ev.data.id);
        if (!w) return;
        waiting.delete(ev.data.id);
        if (ev.data.error) w.reject(new Error(ev.data.error));
        else w.resolve(ev.data);
    };
    const encodeMany = async (inputs: Float32Array[]): Promise<Encoded[]> => {
        if (!inputs.length) return [];
        const n = inputs.length;
        const data = new Float32Array(n * N_BINS * SHINGLE_F);
        inputs.forEach((x, i) => data.set(x, i * N_BINS * SHINGLE_F));
        const id = next++;
        const reply = new Promise<GpuReply>((resolve, reject) => waiting.set(id, { resolve, reject }));
        port.postMessage({ id, n, data } satisfies GpuRequest, [data.buffer]);
        const r = await reply;
        return Array.from({ length: n }, (_, i) => ({ emb: r.emb.slice(i * EMB_DIM, (i + 1) * EMB_DIM), p: r.p[i]! }));
    };
    return { encodeMany, encode: async (input) => (await encodeMany([input]))[0]! };
}

/** Number of whole shingles in `frames` CQT columns. */
export function shingleCount(frames: number): number {
    return frames < SHINGLE_F ? 0 : Math.floor((frames - SHINGLE_F) / HOP_F) + 1;
}

/** Shingle `k` of the frame-major CQT (its first column is absolute frame `base`) as a mean/variance-normalised [144,200] input. */
export function shingleInput(cqt: Float32Array, k: number, out = new Float32Array(N_BINS * SHINGLE_F), base = 0): Float32Array {
    const f0 = k * HOP_F - base;
    let sum = 0;
    for (let f = 0; f < SHINGLE_F; f++) {
        const base = (f0 + f) * N_BINS;
        for (let b = 0; b < N_BINS; b++) {
            const v = cqt[base + b]!;
            out[b * SHINGLE_F + f] = v;
            sum += v;
        }
    }
    const n = out.length;
    const mean = sum / n;
    let ss = 0;
    for (let i = 0; i < n; i++) {
        const d = out[i]! - mean;
        ss += d * d;
    }
    const inv = 1 / (Math.sqrt(ss / n) + 1e-4);
    for (let i = 0; i < n; i++) out[i] = (out[i]! - mean) * inv;
    return out;
}

export async function createEncoder(model: ArrayBuffer | Uint8Array, wasmBase?: string): Promise<Encoder> {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    if (wasmBase) ort.env.wasm.wasmPaths = wasmBase;
    const bytes = model instanceof Uint8Array ? model : new Uint8Array(model);
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    const encode = async (input: Float32Array): Promise<Encoded> => {
        const out = await session.run({ cqt: new ort.Tensor("float32", input, [1, 1, N_BINS, SHINGLE_F]) });
        return {
            emb: Float32Array.from(out.embedding!.data as Float32Array),
            p: (out.singing!.data as Float32Array)[0]!,
        };
    };
    return {
        encode,
        async encodeMany(inputs) {
            const out: Encoded[] = [];
            for (const x of inputs) out.push(await encode(x));
            return out;
        },
    };
}
