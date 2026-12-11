// Stage-2 features: 5 fps Bass Chroma, DLNCO and multi-band onset flux, taken
// from a 144-bin log-CQT window. A track is frame-major, 28 floats per frame:
// [0,12) bass chroma, [12,24) DLNCO, [24,28) onset flux.
import { N_BINS } from "./cqt.ts";

export const CH = 28;
export const TRACK_FPS = 5;

export interface Track {
    /** frames at 5 fps */
    t: number;
    data: Float32Array;
}

const DECAY = [1.0, 0.7, 0.45, 0.25, 0.1];

function l2Rows(x: Float64Array, t: number, off: number, out: Float32Array): void {
    for (let i = 0; i < t; i++) {
        let n = 0;
        for (let c = 0; c < 12; c++) n += x[i * 12 + c]! * x[i * 12 + c]!;
        const inv = 1 / (Math.sqrt(n) + 1e-6);
        for (let c = 0; c < 12; c++) out[i * CH + off + c] = x[i * 12 + c]! * inv;
    }
}

/** `cqt` is frame-major 144-wide and starts at absolute frame `base` (`frames` and `from` are absolute); the window is frames [from, from+len), cut short at the end of the data. */
export function extractMultisignal(cqt: Float32Array, frames: number, from: number, len: number, base = 0): Track {
    const T = Math.max(0, Math.min(len, frames - from));
    const bass = new Float64Array(T * 12);
    const full = new Float64Array(T * 12);
    for (let t = 0; t < T; t++) {
        const o = (from + t - base) * N_BINS;
        for (let c = 0; c < 12; c++) {
            let b = 0;
            let f = 0;
            for (let oct = 0; oct < 6; oct++) {
                const v0 = Math.max(0, cqt[o + oct * 24 + 2 * c]!);
                const v1 = Math.max(0, cqt[o + oct * 24 + 2 * c + 1]!);
                f += v0 + v1;
                if (oct < 2) b += v0 + v1;
            }
            bass[t * 12 + c] = b / 4;
            full[t * 12 + c] = f / 12;
        }
    }
    const dl = new Float64Array(T * 12);
    const onsetCh = new Float64Array(T * 12);
    for (let t = 1; t < T; t++) for (let c = 0; c < 12; c++) onsetCh[t * 12 + c] = Math.max(0, full[t * 12 + c]! - full[(t - 1) * 12 + c]!);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < 12; c++) {
            let a = 0;
            for (let k = 0; k < 5 && k <= t; k++) a += DECAY[k]! * onsetCh[(t - k) * 12 + c]!;
            dl[t * 12 + c] = a;
        }
    const flux = new Float64Array(T * 4);
    for (let t = 1; t < T; t++) {
        const o = (from + t - base) * N_BINS;
        const p = (from + t - 1 - base) * N_BINS;
        for (let band = 0; band < 4; band++) {
            let a = 0;
            for (let b = band * 36; b < band * 36 + 36; b++) a += Math.max(0, Math.max(0, cqt[o + b]!) - Math.max(0, cqt[p + b]!));
            flux[t * 4 + band] = a / 36;
        }
    }

    const n5 = Math.floor(T / 5);
    const T5 = n5 === 0 ? 1 : n5;
    const down = (src: Float64Array, d: number): Float64Array => {
        const out = new Float64Array(T5 * d);
        if (n5 === 0) {
            for (let c = 0; c < d; c++) {
                let a = 0;
                for (let t = 0; t < T; t++) a += src[t * d + c]!;
                out[c] = T ? a / T : 0;
            }
            return out;
        }
        for (let i = 0; i < n5; i++)
            for (let c = 0; c < d; c++) {
                let a = 0;
                for (let k = 0; k < 5; k++) a += src[(i * 5 + k) * d + c]!;
                out[i * d + c] = a / 5;
            }
        return out;
    };
    const data = new Float32Array(T5 * CH);
    l2Rows(down(bass, 12), T5, 0, data);
    l2Rows(down(dl, 12), T5, 12, data);
    const on = down(flux, 4);
    for (let c = 0; c < 4; c++) {
        let m = 0;
        for (let i = 0; i < T5; i++) m += on[i * 4 + c]!;
        m /= T5;
        let v = 0;
        for (let i = 0; i < T5; i++) v += (on[i * 4 + c]! - m) ** 2;
        const sd = Math.sqrt(v / T5) + 1e-5;
        for (let i = 0; i < T5; i++) data[i * CH + 24 + c] = (on[i * 4 + c]! - m) / sd;
    }
    return { t: T5, data };
}

/** Unpack a DB track (int8 [T,28]): bass and DLNCO /127, onset * 4/127. */
export function unpackTrack(packed: Int8Array, t: number): Track {
    const data = new Float32Array(t * CH);
    for (let i = 0; i < t; i++) {
        for (let c = 0; c < 24; c++) data[i * CH + c] = packed[i * CH + c]! * (1 / 127);
        for (let c = 24; c < 28; c++) data[i * CH + c] = packed[i * CH + c]! * (4 / 127);
    }
    return { t, data };
}
