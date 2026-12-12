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

export function alignWindow(tq: number, tr: number, coarse: number | null, radius: number): [number, number] {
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

/** Spec with each 12-channel chroma group replaced by its DFT over the channel axis (bin-major, [f*12+j]). */
interface CxBins {
    re: Float64Array;
    im: Float64Array;
}
interface GSpec {
    bass: CxBins;
    dl: CxBins;
    /** raw spectra of channels 24..27 (onset) */
    on: Spec;
}

const C12 = new Float64Array(12);
const S12 = new Float64Array(12);
for (let m = 0; m < 12; m++) {
    C12[m] = Math.cos((2 * Math.PI * m) / 12);
    S12[m] = Math.sin((2 * Math.PI * m) / 12);
}
const SQ3_2 = Math.sqrt(3) / 2;
const t12r = new Float64Array(12);
const t12i = new Float64Array(12);

/** 12-point DFT of (xr, xi), sg = -1 forward / +1 inverse (unscaled), written to (yr, yi); in and out must differ. */
function dft12(xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array, sg: number): void {
    // n = 3*n1 + n2, k = k1 + 4*k2
    for (let n2 = 0; n2 < 3; n2++) {
        const x0r = xr[n2]!;
        const x0i = xi[n2]!;
        const x1r = xr[3 + n2]!;
        const x1i = xi[3 + n2]!;
        const x2r = xr[6 + n2]!;
        const x2i = xi[6 + n2]!;
        const x3r = xr[9 + n2]!;
        const x3i = xi[9 + n2]!;
        const aR = x0r + x2r;
        const aI = x0i + x2i;
        const bR = x0r - x2r;
        const bI = x0i - x2i;
        const cR = x1r + x3r;
        const cI = x1i + x3i;
        const dR = x1r - x3r;
        const dI = x1i - x3i;
        const o = n2 * 4;
        t12r[o] = aR + cR;
        t12i[o] = aI + cI;
        t12r[o + 1] = bR - sg * dI;
        t12i[o + 1] = bI + sg * dR;
        t12r[o + 2] = aR - cR;
        t12i[o + 2] = aI - cI;
        t12r[o + 3] = bR + sg * dI;
        t12i[o + 3] = bI - sg * dR;
    }
    for (let k1 = 0; k1 < 4; k1++) {
        const x0r = t12r[k1]!;
        const x0i = t12i[k1]!;
        let x1r = t12r[4 + k1]!;
        let x1i = t12i[4 + k1]!;
        let x2r = t12r[8 + k1]!;
        let x2i = t12i[8 + k1]!;
        if (k1 > 0) {
            const c1 = C12[k1]!;
            const s1 = sg * S12[k1]!;
            const c2 = C12[(2 * k1) % 12]!;
            const s2 = sg * S12[(2 * k1) % 12]!;
            const nr1 = x1r * c1 - x1i * s1;
            x1i = x1r * s1 + x1i * c1;
            x1r = nr1;
            const nr2 = x2r * c2 - x2i * s2;
            x2i = x2r * s2 + x2i * c2;
            x2r = nr2;
        }
        const sR = x1r + x2r;
        const sI = x1i + x2i;
        const dR = x1r - x2r;
        const dI = x1i - x2i;
        yr[k1] = x0r + sR;
        yi[k1] = x0i + sI;
        const mR = x0r - 0.5 * sR;
        const mI = x0i - 0.5 * sI;
        yr[k1 + 4] = mR - sg * SQ3_2 * dI;
        yi[k1 + 4] = mI + sg * SQ3_2 * dR;
        yr[k1 + 8] = mR + sg * SQ3_2 * dI;
        yi[k1 + 8] = mI - sg * SQ3_2 * dR;
    }
}

const gr = new Float64Array(12);
const gi = new Float64Array(12);
const go = new Float64Array(12);
const gp = new Float64Array(12);

function channelDft(s: Spec, ch0: number, nfft: number): CxBins {
    const re = new Float64Array(nfft * 12);
    const im = new Float64Array(nfft * 12);
    for (let f = 0; f < nfft; f++) {
        for (let c = 0; c < 12; c++) {
            gr[c] = s.re[ch0 + c]![f]!;
            gi[c] = s.im[ch0 + c]![f]!;
        }
        dft12(gr, gi, go, gp, -1);
        for (let j = 0; j < 12; j++) {
            re[f * 12 + j] = go[j]!;
            im[f * 12 + j] = gp[j]!;
        }
    }
    return { re, im };
}

function toG(s: Spec, nfft: number): GSpec {
    return {
        bass: channelDft(s, 0, nfft),
        dl: channelDft(s, 12, nfft),
        on: { re: s.re.slice(24), im: s.im.slice(24) },
    };
}

const querySpectra = new WeakMap<Track, Map<number, GSpec>>();

function qSpec(q: Track, nfft: number): GSpec {
    let m = querySpectra.get(q);
    if (!m) querySpectra.set(q, (m = new Map()));
    let s = m.get(nfft);
    if (!s) m.set(nfft, (s = toG(spectra(q.data, 0, q.t, 0, 28, nfft), nfft)));
    return s;
}

// Reference spectra of whole tracks (lo = 0) under a byte budget; least recently used is evicted first.
// per worker; a VOD runs several workers at once
const REF_BUDGET = 32 * 1024 * 1024;
const refCache = new Map<Track, { len: number; nfft: number; spec: GSpec; bytes: number }>();
let refBytes = 0;

function rSpec(r: Track, lo: number, len: number, nfft: number): GSpec {
    if (lo !== 0) return toG(spectra(r.data, lo, len, 0, 28, nfft), nfft);
    const hit = refCache.get(r);
    if (hit && hit.len === len && hit.nfft === nfft) {
        refCache.delete(r);
        refCache.set(r, hit);
        return hit.spec;
    }
    if (hit) {
        refCache.delete(r);
        refBytes -= hit.bytes;
    }
    const spec = toG(spectra(r.data, 0, len, 0, 28, nfft), nfft);
    const bytes = nfft * 8 * (12 * 4 + 8);
    refCache.set(r, { len, nfft, spec, bytes });
    refBytes += bytes;
    for (const [k, v] of refCache) {
        if (refBytes <= REF_BUDGET || k === r) break;
        refCache.delete(k);
        refBytes -= v.bytes;
    }
    return spec;
}

let scr = { nfft: 0, sr: [] as Float64Array[], si: [] as Float64Array[], zr: new Float64Array(0), zi: new Float64Array(0) };
function scratch(nfft: number): typeof scr {
    if (scr.nfft !== nfft) {
        const sr: Float64Array[] = [];
        const si: Float64Array[] = [];
        for (let i = 0; i < SHIFTS; i++) {
            sr.push(new Float64Array(nfft));
            si.push(new Float64Array(nfft));
        }
        scr = { nfft, sr, si, zr: new Float64Array(nfft), zi: new Float64Array(nfft) };
    }
    return scr;
}

/** Correlation grids (12 shifts x L lags) of one 12-channel group, each normalised by tq. */
function grid12(qs: CxBins, rs: CxBins, nfft: number, l: number, tq: number): Float64Array[] {
    const out: Float64Array[] = [];
    const { sr, si, zr, zi } = scratch(nfft);
    // the channel-axis DFT turns the 12 circular shifts into one product plus one inverse 12-point DFT per bin
    for (let f = 0; f < nfft; f++) {
        const o = f * 12;
        for (let j = 0; j < 12; j++) {
            const ar = rs.re[o + j]!;
            const ai = rs.im[o + j]!;
            const br = qs.re[o + j]!;
            const bi = qs.im[o + j]!;
            gr[j] = ar * br + ai * bi;
            gi[j] = ai * br - ar * bi;
        }
        dft12(gr, gi, go, gp, 1);
        for (let h = 0; h < 12; h++) {
            sr[h]![f] = go[h]!;
            si[h]![f] = gp[h]!;
        }
    }
    const scale = 1 / (12 * nfft * tq);
    for (let s = 0; s < SHIFTS; s += 2) {
        const i0 = (SHIFT0 + s + 12) % 12;
        const i1 = (SHIFT0 + s + 1 + 12) % 12;
        const r0 = sr[i0]!;
        const q0 = si[i0]!;
        const r1 = sr[i1]!;
        const q1 = si[i1]!;
        for (let f = 0; f < nfft; f++) {
            zr[f] = r0[f]! - q1[f]!;
            zi[f] = q0[f]! + r1[f]!;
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
    const [lo, hi] = alignWindow(tq, tr, coarse, radius);
    const l = hi - lo + 1;
    const nfft = Math.max(2, nextPow2(hi - lo + tq));
    const qs = qSpec(q, nfft);
    const rs = rSpec(r, lo, hi - lo + tq, nfft);

    const bass = grid12(qs.bass, rs.bass, nfft, l, tq);
    const dl = grid12(qs.dl, rs.dl, nfft, l, tq);

    const zr = new Float64Array(nfft);
    const zi = new Float64Array(nfft);
    for (let c = 24; c < 28; c++) {
        const rr = rs.on.re[c - 24]!;
        const ri = rs.on.im[c - 24]!;
        const qr = qs.on.re[c - 24]!;
        const qi = qs.on.im[c - 24]!;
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
