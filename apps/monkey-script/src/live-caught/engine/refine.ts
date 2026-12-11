// Offline boundary refinement of live-caught v0.7.0 (`refine.py`): a DB song's whole reference arrangement is
// cross-correlated against the audio around the tracker's segment and the per-frame similarity along the best
// diagonal is cut with a max-subarray change point; an Unknown Song's edges are walked over a CQT music-activity
// mask. Works on the compact `FeatureStore` rows instead of whole-recording tracks, so a batch of finished
// segments can be refined while the stream is still running.
import { type Activity, type Rows5 } from "./features.ts";
import { fft, nextPow2 } from "./fft.ts";
import { CH, type Track } from "./signals.ts";
import { rint, round } from "./util.ts";

const FPS5 = 5;
const FPS25 = 25;
const W_BASS = 0.45;
const W_DLNCO = 0.4;
const W_ONSET = 0.15;
const CHANGE_THR = 0.1;
export const MIN_SONG_S = 10;

export interface SongFit {
    startS: number;
    endS: number;
    score: number;
    aid: number;
}

/** Kadane over sim - thr: [begin, end) of the best run, [0, 0) when nothing is above thr. */
export function bestChangeInterval(sim: Float32Array, thr = CHANGE_THR): [number, number] {
    let best = 0;
    let bs = 0;
    let be = 0;
    let cur = 0;
    let cs = 0;
    for (let i = 0; i < sim.length; i++) {
        if (cur <= 0) {
            cur = 0;
            cs = i;
        }
        cur += sim[i]! - thr;
        if (cur > best) {
            best = cur;
            bs = cs;
            be = i + 1;
        }
    }
    return [bs, be];
}

/** In place: per-frame mean over the 12 pitch classes removed, then L2 renormalised. */
function zeroMean12(row: Float64Array | Float32Array): void {
    let m = 0;
    for (let c = 0; c < 12; c++) m += row[c]!;
    m /= 12;
    let n = 0;
    for (let c = 0; c < 12; c++) {
        row[c] = row[c]! - m;
        n += row[c]! * row[c]!;
    }
    const inv = 1 / (Math.sqrt(n) + 1e-6);
    for (let c = 0; c < 12; c++) row[c] = row[c]! * inv;
}

function zeroMeanBlock(src: ArrayLike<number>, off: number, rows: number, from: number): Float32Array {
    const out = new Float32Array(rows * 12);
    for (let i = 0; i < rows; i++) {
        const r = out.subarray(i * 12, i * 12 + 12);
        for (let c = 0; c < 12; c++) r[c] = src[(from + i) * CH + off + c]!;
        zeroMean12(r);
    }
    return out;
}

interface Spec {
    re: Float64Array;
    im: Float64Array;
}

/** Complex spectra of `cols` columns of a [rows, cols] row-major signal, zero padded to nfft. */
function spectra(x: Float32Array | Float64Array, rows: number, cols: number, nfft: number): Spec[] {
    const out: Spec[] = [];
    for (let c = 0; c < cols; c++) {
        const re = new Float64Array(nfft);
        const im = new Float64Array(nfft);
        for (let i = 0; i < rows; i++) re[i] = x[i * cols + c]!;
        fft(re, im);
        out.push({ re, im });
    }
    return out;
}

function column(src: Float32Array, off: number, width: number, from: number, rows: number): Float32Array {
    const out = new Float32Array(rows * width);
    for (let i = 0; i < rows; i++) for (let c = 0; c < width; c++) out[i * width + c] = src[(from + i) * CH + off + c]!;
    return out;
}

interface Align {
    t0: number;
    key: number;
    score: number;
    q0: number;
    q1: number;
}

/** Places the whole reference `r` on the audio rows `q` so that it overlaps [tLo, tHi] (abs. seconds). */
export function fullSongAlign(q: Rows5, r: Track, tLo: number, tHi: number, prevEndS: number, nextStartS: number): Align {
    const Tr = r.t;
    const q0 = Math.max(q.base, rint(prevEndS * FPS5), rint(tLo * FPS5) - Tr);
    const q1 = Math.min(q.base + q.t, rint(nextStartS * FPS5), rint(tHi * FPS5) + Tr);
    const nq = q1 - q0;
    const none = { t0: 0, key: 0, score: 0, q0, q1 };
    if (nq < 10 || Tr < 10) return none;
    const loL = Math.max(-(Tr - 1), rint(tLo * FPS5) - Tr - q0);
    const hiL = Math.min(nq - 1, rint(tHi * FPS5) - q0);
    if (hiL < loL) return none;
    const nfft = nextPow2(nq + Tr - 1);
    const from = q0 - q.base;
    const Fqb = spectra(zeroMeanBlock(q.data, 0, nq, from), nq, 12, nfft);
    const Fqd = spectra(zeroMeanBlock(q.data, 12, nq, from), nq, 12, nfft);
    const Fqo = spectra(column(q.data, 24, 4, from, nq), nq, 4, nfft);
    const Frb = spectra(zeroMeanBlock(r.data, 0, Tr, 0), Tr, 12, nfft);
    const Frd = spectra(zeroMeanBlock(r.data, 12, Tr, 0), Tr, 12, nfft);
    const Fro = spectra(column(r.data, 24, 4, 0, Tr), Tr, 4, nfft);
    // onset term: the same for every key
    const onRe = new Float64Array(nfft);
    const onIm = new Float64Array(nfft);
    for (let b = 0; b < 4; b++) {
        const a = Fqo[b]!;
        const c = Fro[b]!;
        for (let i = 0; i < nfft; i++) {
            onRe[i] = onRe[i]! + (a.re[i]! * c.re[i]! + a.im[i]! * c.im[i]!) * (W_ONSET / 4);
            onIm[i] = onIm[i]! + (a.im[i]! * c.re[i]! - a.re[i]! * c.im[i]!) * (W_ONSET / 4);
        }
    }
    const re = new Float64Array(nfft);
    const im = new Float64Array(nfft);
    let best = { score: -Infinity, lag: 0, key: 0 };
    for (let k = -6; k < 6; k++) {
        re.set(onRe);
        im.set(onIm);
        for (let c = 0; c < 12; c++) {
            // np.roll(Fq, k, axis=1): rolled[c] = Fq[(c - k) mod 12]
            const s = (((c - k) % 12) + 12) % 12;
            for (const [Fq, Fr, w] of [
                [Fqb, Frb, W_BASS],
                [Fqd, Frd, W_DLNCO],
            ] as const) {
                const a = Fq[s]!;
                const b = Fr[c]!;
                for (let i = 0; i < nfft; i++) {
                    re[i] = re[i]! + (a.re[i]! * b.re[i]! + a.im[i]! * b.im[i]!) * w;
                    im[i] = im[i]! + (a.im[i]! * b.re[i]! - a.re[i]! * b.im[i]!) * w;
                }
            }
        }
        fft(re, im, true);
        for (let lag = loL; lag <= hiL; lag++) {
            const v = re[((lag % nfft) + nfft) % nfft]! / nfft;
            if (v > best.score) best = { score: v, lag, key: k };
        }
    }
    return { t0: (q0 + best.lag) / FPS5, key: best.key, score: best.score, q0, q1 };
}

/** Per-frame similarity of audio rows [qs, qe) (abs.) with reference rows [qs - i0, ...) in key roll k. */
export function diagonalSimilarity(q: Rows5, r: Track, i0: number, k: number, qs: number, qe: number): Float32Array {
    const rs = qs - i0;
    const n = Math.min(qe - qs, r.t - rs);
    if (n <= 0 || rs < 0) return new Float32Array(0);
    const out = new Float32Array(n);
    const qb = new Float64Array(12);
    const qd = new Float64Array(12);
    const rb = new Float64Array(12);
    const rd = new Float64Array(12);
    for (let i = 0; i < n; i++) {
        const qo = (qs - q.base + i) * CH;
        const ro = (rs + i) * CH;
        for (let c = 0; c < 12; c++) {
            // np.roll(x, k, axis=1)
            const s = (((c - k) % 12) + 12) % 12;
            qb[c] = q.data[qo + s]!;
            qd[c] = q.data[qo + 12 + s]!;
            rb[c] = r.data[ro + c]!;
            rd[c] = r.data[ro + 12 + c]!;
        }
        zeroMean12(qb);
        zeroMean12(qd);
        zeroMean12(rb);
        zeroMean12(rd);
        let sb = 0;
        let sd = 0;
        let so = 0;
        for (let c = 0; c < 12; c++) {
            sb += qb[c]! * rb[c]!;
            sd += qd[c]! * rd[c]!;
        }
        for (let c = 0; c < 4; c++) so += q.data[qo + 24 + c]! * r.data[ro + 24 + c]!;
        out[i] = W_BASS * sb + W_DLNCO * sd + (W_ONSET * so) / 4;
    }
    return out;
}

/** The best arrangement's change-point interval for a DB-song piece; null if no arrangement aligns. */
export function fitSong(q: Rows5, refs: Track[], startS: number, endS: number, prevEndS: number, nextStartS: number, aids: number[]): SongFit | null {
    let best: SongFit | null = null;
    refs.forEach((r, n) => {
        const a = fullSongAlign(q, r, startS, endS, prevEndS, nextStartS);
        if (a.score <= 0) return;
        const i0 = rint(a.t0 * FPS5);
        const qs = Math.max(a.q0, i0);
        const sim = diagonalSimilarity(q, r, i0, a.key, qs, a.q1);
        const [bs, be] = bestChangeInterval(sim);
        const fit = { startS: rnd1((qs + bs) / FPS5), endS: rnd1((qs + be) / FPS5), score: a.score, aid: aids[n]! };
        if (best === null || a.score > best.score) best = fit;
    });
    return best;
}

export function rnd1(x: number): number {
    return round(x, 1);
}
/** Walks an Unknown Song piece's edges over the music-activity mask; absolute seconds in and out. */
export function refineUnknown(sig: Activity, startS: number, endS: number, prevEndS: number, nextStartS: number): [number, number] {
    const { base, end: T } = sig;
    const n = T - base;
    const i0 = rint(startS * FPS25);
    const i1 = Math.min(T - 1, rint(endS * FPS25));
    if (i1 <= i0 + 25 || i0 < base) return [startS, endS];
    const med = (() => {
        const xs = Array.from(sig.eAll.subarray(i0 - base, i1 - base)).sort((a, b) => a - b);
        const m = xs.length >> 1;
        return xs.length % 2 ? xs[m]! : 0.5 * (xs[m - 1]! + xs[m]!);
    })();
    const thrSil = Math.min(0.45, Math.max(0.18, 0.1 * med));
    const active = new Uint8Array(n);
    for (let j = 0; j < n; j++)
        active[j] = sig.eAll[j]! >= thrSil && (sig.eBass[j]! >= 0.35 || sig.eHigh[j]! >= 0.35 || sig.tonal[j]! >= 0.55) ? 1 : 0;
    const act = (i: number) => active[i - base] === 1;
    const minI = Math.max(base, rint(prevEndS * FPS25), i0 - 55 * FPS25);
    const maxI = Math.min(T - 1, rint(nextStartS * FPS25), i1 + 35 * FPS25);
    const gap = Math.trunc(0.5 * FPS25);
    const walk = (i: number, step: number, stop: number): number => {
        let last = i;
        let j = i + step;
        while ((j - stop) * step <= 0) {
            if (act(j)) last = j;
            else if (Math.abs(j - last) > gap) break;
            j += step;
        }
        return last;
    };
    const firstActive = (i: number, step: number, stop: number): number | null => {
        for (let j = i; (j - stop) * step <= 0; j += step) if (act(j)) return j;
        return null;
    };
    let s: number;
    if (act(i0)) s = walk(i0, -1, minI);
    else s = firstActive(i0, 1, i1) ?? i0;
    let e: number;
    if (act(i1)) e = walk(i1, 1, maxI);
    else e = firstActive(i1, -1, s) ?? i1;
    if (e <= s) return [startS, endS];
    return [rnd1(s / FPS25), rnd1((e + 1) / FPS25)];
}

/** A piece of a timeline being refined. */
export interface Piece {
    start: number;
    end: number;
    /** a song id, or `unknown_song` / `not_singing` */
    label: string;
    song: boolean;
    /** carried over for songs */
    src?: unknown;
}
export const UNKNOWN = "unknown_song";
export const NOT_SINGING = "not_singing";

export interface RefineContext {
    q: Rows5;
    sig: Activity;
    /** reference tracks and arrangement ids of a song uuid; songs are loaded */
    refs(songId: string): { aids: number[]; tracks: Track[] };
    /** end of the last refined song / of the last non-Not-Singing piece before the batch */
    prevSongEndS: number;
    prevActiveEndS: number;
    /** start of the next song / of the next non-Not-Singing piece after the batch (coarse) */
    nextSongStartS: number;
    nextActiveStartS: number;
}

function merge(rs: Piece[]): Piece[] {
    const out: Piece[] = [];
    for (const r of rs) {
        const last = out[out.length - 1];
        if (last && last.label === r.label && Math.abs(last.end - r.start) < 1e-6 && !(r.song && last.src !== r.src)) last.end = r.end;
        else out.push({ ...r });
    }
    return out;
}

/** Subtracts the (sorted) intervals `cut` from [a, b). */
function minus(a: number, b: number, cut: Piece[]): [number, number][] {
    const out: [number, number][] = [];
    let cur = a;
    for (const s of cut) {
        if (s.end <= cur || s.start >= b) continue;
        if (s.start > cur) out.push([cur, s.start]);
        cur = Math.max(cur, s.end);
    }
    if (cur < b) out.push([cur, b]);
    return out;
}

/**
 * Refines a batch of coarse pieces (a gap-free partition of [B0, B1)): `refine_timeline`'s DB-song pass, the fall back
 * of a dropped song to the singing state (Unknown here), then the Unknown Song edge walk. Returns a partition of
 * [B0, B1') where B1' >= B1 when the last piece was extended into the pending part after the batch.
 */
export function refineBatch(coarse: Piece[], ctx: RefineContext): Piece[] {
    const b0 = coarse[0]!.start;
    const b1 = coarse[coarse.length - 1]!.end;
    const songs = coarse.filter((p) => p.song);
    const kept: Piece[] = [];
    let prevEnd = Math.max(b0, ctx.prevSongEndS);
    for (const [i, s] of songs.entries()) {
        const before = songs.slice(0, i).filter((p) => p.end <= s.start + 1e-6 && p.label !== s.label);
        const after = songs.slice(i + 1).filter((p) => p.start >= s.end - 1e-6 && p.label !== s.label);
        const lo = Math.max(prevEnd, before.length ? before[before.length - 1]!.end : 0);
        const hi = after.length ? after[0]!.start : ctx.nextSongStartS;
        const { aids, tracks } = ctx.refs(s.label);
        const fit = fitSong(ctx.q, tracks, s.start, s.end, lo, hi, aids);
        if (fit === null || fit.endS - fit.startS < MIN_SONG_S) continue;
        const st = Math.max(lo, fit.startS);
        const en = Math.max(st + 1, Math.min(hi, fit.endS));
        kept.push({ ...s, start: rnd1(st), end: rnd1(en) });
        prevEnd = rnd1(en);
    }
    const end = Math.max(b1, ...kept.map((k) => k.end));
    // the refined songs win; the rest keeps the coarse states, a dropped or trimmed song falls back to Unknown
    const rs: Piece[] = [...kept];
    for (const p of coarse) {
        for (const [a, b] of minus(p.start, p.end, kept)) rs.push({ start: a, end: b, label: p.song ? UNKNOWN : p.label, song: false });
    }
    if (end > b1) for (const [a, b] of minus(b1, end, kept)) rs.push({ start: a, end: b, label: NOT_SINGING, song: false });
    const part = merge(rs.sort((a, b) => a.start - b.start));
    const out: Piece[] = [];
    for (const [i, r] of part.entries()) {
        if (r.label !== UNKNOWN) {
            out.push({ ...r });
            continue;
        }
        let prevE = ctx.prevActiveEndS;
        for (const x of out) if (x.label !== NOT_SINGING) prevE = Math.max(prevE, x.end);
        const nxt = part.slice(i + 1).find((x) => x.label !== NOT_SINGING)?.start ?? ctx.nextActiveStartS;
        const [a, b] = refineUnknown(ctx.sig, r.start, r.end, prevE, nxt);
        out.push({ ...r, start: a, end: b });
    }
    // an extended Unknown piece eats into its Not Singing neighbours; re-cover [B0, end)
    const active = merge(out.filter((x) => x.label !== NOT_SINGING).sort((a, b) => a.start - b.start));
    const res: Piece[] = [];
    let t = b0;
    for (const r of active) {
        const s = Math.max(r.start, t);
        if (s > t + 1e-6) res.push({ start: t, end: s, label: NOT_SINGING, song: false });
        if (r.end > s) res.push({ ...r, start: s });
        t = Math.max(t, r.end);
    }
    const last = Math.max(end, t);
    if (last > t + 1e-6) res.push({ start: t, end: last, label: NOT_SINGING, song: false });
    return merge(res);
}
