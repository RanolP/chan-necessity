// ONNX encoder of live-caught v0.7.0 (CQT-ResNet embedding + singing head),
// INT8 on onnxruntime-web WASM, one 8 s shingle per run (the model's batch is fixed at 1).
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
    return {
        async encode(input) {
            const out = await session.run({ cqt: new ort.Tensor("float32", input, [1, 1, N_BINS, SHINGLE_F]) });
            return {
                emb: Float32Array.from(out.embedding!.data as Float32Array),
                p: (out.singing!.data as Float32Array)[0]!,
            };
        },
    };
}
