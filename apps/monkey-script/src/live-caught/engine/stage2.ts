// Stage-2 fine alignment: FFT cross-correlation of the query's bass chroma,
// DLNCO and onset flux against a reference track over 12 key shifts, fused as
// z-scores. Same semantics as the reference's GpuAligner.
import { fft, nextPow2 } from "./fft.ts";
import { CH, TRACK_FPS, type Track } from "./signals.ts";
import { rint } from "./util.ts";

export interface AlignmentScore {
    combinedScore: number;
    peakZ: number;
    offsetS: number;
    /** key shift of the query relative to the reference */
    semitone: number;
}

export const ZERO_ALIGN: AlignmentScore = { combinedScore: 0, peakZ: 0, offsetS: 0, semitone: 0 };

const SHIFTS = 12;
const SHIFT0 = -6;

function window(tq: number, tr: number, coarse: number | null, radius: number): [number, number] {
    if (coarse !== null) {
        const c = rint(coarse * TRACK_FPS);
        const rad = rint(radius * TRACK_FPS);
        const lo = Math.max(0, c - rad);
        const hi = Math.min(tr - tq, c + rad);
        if (hi > lo) return [lo, hi];
    }
    return [0, tr - tq];
}

interface Spec {
    re: Float64Array[];
    im: Float64Array[];
}

/** Spectra of `n` real channels of `t.data[from..from+len)`, two channels per complex FFT. */
function spectra(data: Float32Array, from: number, len: number, ch0: number, n: number, nfft: number): Spec {
    const re: Float64Array[] = [];
    const im: Float64Array[] = [];
    for (let c = 0; c < n; c += 2) {
        const zr = new Float64Array(nfft);
        const zi = new Float64Array(nfft);
        const two = c + 1 < n;
        for (let t = 0; t < len; t++) {
            zr[t] = data[(from + t) * CH + ch0 + c]!;
            if (two) zi[t] = data[(from + t) * CH + ch0 + c + 1]!;
        }
        fft(zr, zi);
        const ar = new Float64Array(nfft);
        const ai = new Float64Array(nfft);
        const br = new Float64Array(nfft);
        const bi = new Float64Array(nfft);
        for (let k = 0; k < nfft; k++) {
            const m = (nfft - k) & (nfft - 1);
            ar[k] = 0.5 * (zr[k]! + zr[m]!);
            ai[k] = 0.5 * (zi[k]! - zi[m]!);
            br[k] = 0.5 * (zi[k]! + zi[m]!);
            bi[k] = -0.5 * (zr[k]! - zr[m]!);
        }
        re.push(ar);
        im.push(ai);
        if (two) {
            re.push(br);
            im.push(bi);
        }
    }
    return { re, im };
}

const querySpectra = new WeakMap<Track, Map<number, Spec>>();

function qSpec(q: Track, nfft: number): Spec {
    let m = querySpectra.get(q);
    if (!m) querySpectra.set(q, (m = new Map()));
    let s = m.get(nfft);
    if (!s) m.set(nfft, (s = spectra(q.data, 0, q.t, 0, 28, nfft)));
    return s;
}

/** Correlation grids (12 shifts x L lags) of one 12-channel group, each normalised by tq. */
function grid12(qs: Spec, rs: Spec, ch0: number, nfft: number, l: number, tq: number): Float64Array[] {
    const out: Float64Array[] = [];
    const sr = new Float64Array(nfft);
    const si = new Float64Array(nfft);
    const scale = 1 / (nfft * tq);
    for (let s = 0; s < SHIFTS; s += 2) {
        const zr = new Float64Array(nfft);
        const zi = new Float64Array(nfft);
        for (let k = 0; k < 2; k++) {
            const sh = SHIFT0 + s + k;
            sr.fill(0);
            si.fill(0);
            for (let c = 0; c < 12; c++) {
                const q = ch0 + ((((c - sh) % 12) + 12) % 12);
                const rr = rs.re[ch0 + c]!;
                const ri = rs.im[ch0 + c]!;
                const qr = qs.re[q]!;
                const qi = qs.im[q]!;
                for (let f = 0; f < nfft; f++) {
                    sr[f] = sr[f]! + rr[f]! * qr[f]! + ri[f]! * qi[f]!;
                    si[f] = si[f]! + ri[f]! * qr[f]! - rr[f]! * qi[f]!;
                }
            }
            // pack: z = C0 + i*C1
            if (k === 0) {
                zr.set(sr);
                zi.set(si);
            } else {
                for (let f = 0; f < nfft; f++) {
                    zr[f] = zr[f]! - si[f]!;
                    zi[f] = zi[f]! + sr[f]!;
                }
            }
        }
        fft(zr, zi, true);
        const a = new Float64Array(l);
        const b = new Float64Array(l);
        for (let i = 0; i < l; i++) {
            a[i] = zr[i]! * scale;
            b[i] = zi[i]! * scale;
        }
        out.push(a, b);
    }
    return out;
}

function zStats(arrs: Float64Array[]): [number, number] {
    let n = 0;
    let m = 0;
    for (const a of arrs) {
        for (let i = 0; i < a.length; i++) m += a[i]!;
        n += a.length;
    }
    m /= n;
    let v = 0;
    for (const a of arrs) for (let i = 0; i < a.length; i++) v += (a[i]! - m) ** 2;
    return [m, Math.sqrt(v / n) + 1e-5];
}

/** Align query `q` onto `r`; `coarse` narrows the offset search to coarse +- radius seconds. */
export function align(q: Track, r: Track, coarse: number | null, radius: number): AlignmentScore {
    const tq = q.t;
    const tr = r.t;
    if (tr < tq + 2) return ZERO_ALIGN;
    const [lo, hi] = window(tq, tr, coarse, radius);
    const l = hi - lo + 1;
    const nfft = Math.max(2, nextPow2(hi - lo + tq));
    const qs = qSpec(q, nfft);
    const rs = spectra(r.data, lo, hi - lo + tq, 0, 28, nfft);

    const bass = grid12(qs, rs, 0, nfft, l, tq);
    const dl = grid12(qs, rs, 12, nfft, l, tq);

    const zr = new Float64Array(nfft);
    const zi = new Float64Array(nfft);
    for (let c = 24; c < 28; c++) {
        const rr = rs.re[c]!;
        const ri = rs.im[c]!;
        const qr = qs.re[c]!;
        const qi = qs.im[c]!;
        for (let f = 0; f < nfft; f++) {
            zr[f] = zr[f]! + rr[f]! * qr[f]! + ri[f]! * qi[f]!;
            zi[f] = zi[f]! + ri[f]! * qr[f]! - rr[f]! * qi[f]!;
        }
    }
    fft(zr, zi, true);
    const onset = new Float64Array(l);
    for (let i = 0; i < l; i++) onset[i] = zr[i]! / (nfft * tq * 4);

    const [mb, sb] = zStats(bass);
    const [md, sd] = zStats(dl);
    const [mo, so] = zStats([onset]);
    let best = -Infinity;
    let bs = 0;
    let bl = 0;
    for (let s = 0; s < SHIFTS; s++) {
        const b = bass[s]!;
        const d = dl[s]!;
        for (let i = 0; i < l; i++) {
            const z = 0.45 * ((b[i]! - mb) / sb) + 0.35 * ((d[i]! - md) / sd) + 0.2 * ((onset[i]! - mo) / so);
            if (z > best) {
                best = z;
                bs = s;
                bl = i;
            }
        }
    }
    const raw = 0.45 * bass[bs]![bl]! + 0.35 * dl[bs]![bl]! + 0.2 * Math.max(0, onset[bl]!);
    return { combinedScore: raw, peakZ: best, offsetS: (lo + bl) / TRACK_FPS, semitone: -(SHIFT0 + bs) };
}
