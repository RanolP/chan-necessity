// The compact per-frame features offline boundary refinement (v0.7.0 `refine.py`) needs from a stretch
// of audio much longer than the raw CQT window: the 5 fps Stage-2 rows (bass chroma, DLNCO, raw onset flux)
// and, per 25 fps frame, the four raw activity signals behind the Unknown Song edge walk. About 0.6 KB/s.
import { FPS, N_BINS } from "./cqt.ts";
import { CH } from "./signals.ts";

const DECAY = [1.0, 0.7, 0.45, 0.25, 0.1];
const BLOCK = 5;
/** Columns dropped per trim at least (60 s), so copies are amortised. */
const TRIM_BATCH_S = 60;

/** A stretch of 5 fps rows, absolute block index `base` first, onset z-scored with the whole stream's statistics. */
export interface Rows5 {
    base: number;
    t: number;
    /** frame-major [t, 28]; bass chroma and DLNCO L2-normalised, onset flux z-scored */
    data: Float32Array;
}

/** The smoothed activity masks of a stretch of 25 fps frames starting at absolute frame `base`. */
export interface Activity {
    base: number;
    /** absolute frame count (one past the last held frame) */
    end: number;
    eAll: Float32Array;
    eBass: Float32Array;
    eHigh: Float32Array;
    tonal: Float32Array;
}

class Grow {
    data: Float32Array;
    readonly width: number;
    constructor(width: number) {
        this.width = width;
        this.data = new Float32Array(width * 1024);
    }
    ensure(rows: number): void {
        if (rows * this.width > this.data.length) {
            const g = new Float32Array(Math.max(this.data.length * 2, rows * this.width));
            g.set(this.data);
            this.data = g;
        }
    }
}

export class FeatureStore {
    /** seconds of features kept behind the frontier */
    readonly keepS: number;
    constructor(keepS = 600) {
        this.keepS = keepS;
    }
    /** 5 fps: [28] per block, onset flux raw in [24, 28) */
    private rows = new Grow(CH);
    private rowBase = 0;
    private nRows = 0;
    /** 25 fps: [e_all, e_bass, e_high, tonal] raw per frame */
    private act = new Grow(4);
    private actBase = 0;
    private nAct = 0;
    private frames = 0;
    // streaming state
    private prevX = new Float32Array(N_BINS);
    private prevFull = new Float64Array(12);
    private ring = new Float64Array(5 * 12);
    private accBass = new Float64Array(12);
    private accDl = new Float64Array(12);
    private accFlux = new Float64Array(4);
    private accN = 0;
    private sum = new Float64Array(4);
    private sumSq = new Float64Array(4);

    reset(): void {
        this.rowBase = this.nRows = this.actBase = this.nAct = this.frames = this.accN = 0;
        this.prevX.fill(0);
        this.prevFull.fill(0);
        this.ring.fill(0);
        this.accBass.fill(0);
        this.accDl.fill(0);
        this.accFlux.fill(0);
        this.sum.fill(0);
        this.sumSq.fill(0);
    }

    /** Absolute number of 5 fps rows produced. */
    get length(): number {
        return this.nRows;
    }
    /** Bytes held. */
    get bytes(): number {
        return (this.nRows - this.rowBase) * CH * 4 + (this.nAct - this.actBase) * 16;
    }

    /** Consumes the CQT columns not seen yet (`cqt` starts at absolute frame `base`; they must not be trimmed away yet). */
    push(cqt: Float32Array, base: number, frames: number): void {
        for (let f = this.frames; f < frames; f++) this.frame(cqt, (f - base) * N_BINS, f === 0);
        this.frames = frames;
        const cutF = Math.max(0, frames - this.keepS * FPS);
        const cutR = Math.floor(cutF / BLOCK);
        if (cutR - this.rowBase >= TRIM_BATCH_S * 5) {
            const d = cutR - this.rowBase;
            this.rows.data.copyWithin(0, d * CH, (this.nRows - this.rowBase) * CH);
            this.rowBase = cutR;
        }
        if (cutF - this.actBase >= TRIM_BATCH_S * FPS) {
            const d = cutF - this.actBase;
            this.act.data.copyWithin(0, d * 4, (this.nAct - this.actBase) * 4);
            this.actBase = cutF;
        }
    }

    private frame(cqt: Float32Array, o: number, first: boolean): void {
        const x = this.prevX;
        const full = new Float64Array(12);
        const bass = new Float64Array(12);
        let sAll = 0;
        let sBass = 0;
        let sHigh = 0;
        let sq = 0;
        const cur = new Float32Array(N_BINS);
        for (let b = 0; b < N_BINS; b++) {
            const v = Math.max(0, cqt[o + b]!);
            cur[b] = v;
            sAll += v;
            sq += v * v;
            if (b < 48) sBass += v;
            if (b >= 72) sHigh += v;
        }
        for (let c = 0; c < 12; c++) {
            let bsum = 0;
            let fsum = 0;
            for (let oct = 0; oct < 6; oct++) {
                const v = cur[oct * 24 + 2 * c]! + cur[oct * 24 + 2 * c + 1]!;
                fsum += v;
                if (oct < 2) bsum += v;
            }
            bass[c] = bsum / 4;
            full[c] = fsum / 12;
        }
        // DLNCO: positive chroma derivative, decaying over 5 frames
        const idx = (this.nAct % 5) * 12;
        for (let c = 0; c < 12; c++) this.ring[idx + c] = first ? 0 : Math.max(0, full[c]! - this.prevFull[c]!);
        const dl = new Float64Array(12);
        for (let k = 0; k < 5; k++) {
            if (k > this.nAct) break;
            const r = (((this.nAct - k) % 5) + 5) % 5;
            for (let c = 0; c < 12; c++) dl[c] = dl[c]! + DECAY[k]! * this.ring[r * 12 + c]!;
        }
        for (let band = 0; band < 4; band++) {
            let a = 0;
            if (!first) for (let b = band * 36; b < band * 36 + 36; b++) a += Math.max(0, cur[b]! - x[b]!);
            this.accFlux[band] = this.accFlux[band]! + a / 36;
        }
        for (let c = 0; c < 12; c++) {
            this.accBass[c] = this.accBass[c]! + bass[c]!;
            this.accDl[c] = this.accDl[c]! + dl[c]!;
        }
        // 25 fps activity
        this.act.ensure(this.nAct - this.actBase + 1);
        const ai = (this.nAct - this.actBase) * 4;
        const m = sAll / N_BINS;
        this.act.data[ai] = m;
        this.act.data[ai + 1] = sBass / 48;
        this.act.data[ai + 2] = sHigh / (N_BINS - 72);
        this.act.data[ai + 3] = Math.sqrt(Math.max(0, sq / N_BINS - m * m));
        this.nAct++;
        x.set(cur);
        this.prevFull.set(full);
        if (++this.accN === BLOCK) this.block();
    }

    private block(): void {
        this.rows.ensure(this.nRows - this.rowBase + 1);
        const o = (this.nRows - this.rowBase) * CH;
        const d = this.rows.data;
        const l2 = (acc: Float64Array, off: number) => {
            let n = 0;
            for (let c = 0; c < 12; c++) n += (acc[c]! / BLOCK) ** 2;
            const inv = 1 / (Math.sqrt(n) + 1e-6);
            for (let c = 0; c < 12; c++) d[o + off + c] = (acc[c]! / BLOCK) * inv;
        };
        l2(this.accBass, 0);
        l2(this.accDl, 12);
        for (let b = 0; b < 4; b++) {
            const v = this.accFlux[b]! / BLOCK;
            d[o + 24 + b] = v;
            this.sum[b] = this.sum[b]! + v;
            this.sumSq[b] = this.sumSq[b]! + v * v;
        }
        this.accBass.fill(0);
        this.accDl.fill(0);
        this.accFlux.fill(0);
        this.accN = 0;
        this.nRows++;
    }

    /** The held 5 fps rows with the onset flux z-scored over everything seen so far (the offline code z-scores over the whole recording). */
    rows5(): Rows5 {
        const t = this.nRows - this.rowBase;
        const data = this.rows.data.slice(0, t * CH);
        const n = Math.max(1, this.nRows);
        for (let b = 0; b < 4; b++) {
            const mean = this.sum[b]! / n;
            const sd = Math.sqrt(Math.max(0, this.sumSq[b]! / n - mean * mean)) + 1e-5;
            for (let i = 0; i < t; i++) data[i * CH + 24 + b] = (data[i * CH + 24 + b]! - mean) / sd;
        }
        return { base: this.rowBase, t, data };
    }

    /** Boxcar-smoothed (10 frames, zero padded at the ends) activity signals over the held frames. */
    activity(smooth = 10): Activity {
        const n = this.nAct - this.actBase;
        const out = [0, 1, 2, 3].map(() => new Float32Array(n));
        const pre = Math.floor((smooth - 1) / 2);
        for (let s = 0; s < 4; s++) {
            const raw = this.act.data;
            const cs = new Float64Array(n + 1);
            for (let i = 0; i < n; i++) cs[i + 1] = cs[i]! + raw[i * 4 + s]!;
            // np.convolve(..., "same") with a boxcar of length `smooth`: frames [i - smooth + 1 + pre, i + pre]
            for (let i = 0; i < n; i++) {
                const hi = Math.min(n - 1, i + pre);
                const lo = Math.max(0, i + pre - smooth + 1);
                out[s]![i] = (cs[hi + 1]! - cs[lo]!) / smooth;
            }
        }
        return { base: this.actBase, end: this.nAct, eAll: out[0]!, eBass: out[1]!, eHigh: out[2]!, tonal: out[3]! };
    }
}
