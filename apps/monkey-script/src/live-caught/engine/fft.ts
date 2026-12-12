import { FFT_WASM_BASE64 } from "./fft-wasm.ts";

// In-place iterative radix-2 complex FFT on split re/im Float64 arrays. Stages are fused in pairs and the
// twiddles are stored per stage; every butterfly performs the same IEEE operations in the same order as the
// plain radix-2 loop, so results are bit-identical to it (the first stage's multiply by 1 is skipped).

interface Plan { n: number; rev: Uint32Array; wr: Float64Array; wf: Float64Array; wi: Float64Array }
const plans = new Map<number, Plan>();
function plan(n: number): Plan {
    let p = plans.get(n);
    if (p) return p;
    const bits = Math.log2(n);
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
    // stage with half h uses entries [h, 2h): twiddle k = cos/sin(2 pi k h... ) = index k*(n/(2h)) of the n-point table
    const wr = new Float64Array(n), wf = new Float64Array(n), wi = new Float64Array(n);
    for (let h = 1; h < n; h <<= 1) {
        const step = n / (2 * h);
        for (let k = 0; k < h; k++) {
            const w = k * step;
            wr[h + k] = Math.cos((2 * Math.PI * w) / n);
            const s = Math.sin((2 * Math.PI * w) / n);
            wf[h + k] = -s;
            wi[h + k] = s;
        }
    }
    p = { n, rev, wr, wf, wi };
    plans.set(n, p);
    return p;
}
function fftJs(re: Float64Array, im: Float64Array, inverse: boolean): void {
    const n = re.length;
    const { rev, wr, wf, wi } = plan(n);
    for (let i = 0; i < n; i++) {
        const j = rev[i]!;
        if (j > i) { let t = re[i]!; re[i] = re[j]!; re[j] = t; t = im[i]!; im[i] = im[j]!; im[j] = t; }
    }
    const wsn = inverse ? wi : wf;
    // stages half=1 and half=2 fused, first has w=1 (no multiply)
    if (n >= 4) {
        const w1r = wr[3]!, w1i = wsn[3]!;
        for (let s = 0; s < n; s += 4) {
            let ar = re[s]!, ai = im[s]!, br = re[s + 1]!, bi = im[s + 1]!;
            let cr = re[s + 2]!, ci = im[s + 2]!, dr = re[s + 3]!, di = im[s + 3]!;
            const a1r = ar + br, a1i = ai + bi, b1r = ar - br, b1i = ai - bi;
            const c1r = cr + dr, c1i = ci + di, d1r = cr - dr, d1i = ci - di;
            // stage half=2: pairs (a1,c1) w=1 ; (b1,d1) w=w1
            const xr = d1r * w1r - d1i * w1i;
            const xi = d1r * w1i + d1i * w1r;
            re[s] = a1r + c1r; im[s] = a1i + c1i;
            re[s + 2] = a1r - c1r; im[s + 2] = a1i - c1i;
            re[s + 1] = b1r + xr; im[s + 1] = b1i + xi;
            re[s + 3] = b1r - xr; im[s + 3] = b1i - xi;
        }
    } else if (n === 2) {
        const ar = re[0]!, ai = im[0]!, br = re[1]!, bi = im[1]!;
        re[0] = ar + br; im[0] = ai + bi; re[1] = ar - br; im[1] = ai - bi;
        return;
    }
    let h = 4;
    // fuse pairs of stages (h, 2h)
    for (; 4 * h <= n; h <<= 2) {
        const h2 = 2 * h;
        const size = 4 * h;
        for (let s = 0; s < n; s += size) {
            for (let k = 0; k < h; k++) {
                const a0 = s + k, a1 = a0 + h, a2 = a1 + h, a3 = a2 + h;
                const w1r = wr[h + k]!, w1i = wsn[h + k]!;
                // stage h: (a0,a1), (a2,a3), both with w_h[k]
                let xr = re[a1]! * w1r - im[a1]! * w1i;
                let xi = re[a1]! * w1i + im[a1]! * w1r;
                const p0r = re[a0]! + xr, p0i = im[a0]! + xi, p1r = re[a0]! - xr, p1i = im[a0]! - xi;
                xr = re[a3]! * w1r - im[a3]! * w1i;
                xi = re[a3]! * w1i + im[a3]! * w1r;
                const p2r = re[a2]! + xr, p2i = im[a2]! + xi, p3r = re[a2]! - xr, p3i = im[a2]! - xi;
                // stage 2h: (a0,a2) w_2h[k]; (a1,a3) w_2h[k+h]
                const u0r = wr[h2 + k]!, u0i = wsn[h2 + k]!;
                const u1r = wr[h2 + k + h]!, u1i = wsn[h2 + k + h]!;
                xr = p2r * u0r - p2i * u0i;
                xi = p2r * u0i + p2i * u0r;
                re[a0] = p0r + xr; im[a0] = p0i + xi; re[a2] = p0r - xr; im[a2] = p0i - xi;
                xr = p3r * u1r - p3i * u1i;
                xi = p3r * u1i + p3i * u1r;
                re[a1] = p1r + xr; im[a1] = p1i + xi; re[a3] = p1r - xr; im[a3] = p1i - xi;
            }
        }
    }
    // leftover single stage with half = h
    if (h < n) {
        const size = 2 * h;
        for (let s = 0; s < n; s += size) {
            for (let k = 0; k < h; k++) {
                const a = s + k, b = a + h;
                const w1r = wr[h + k]!, w1i = wsn[h + k]!;
                const xr = re[b]! * w1r - im[b]! * w1i;
                const xi = re[b]! * w1i + im[b]! * w1r;
                re[b] = re[a]! - xr; im[b] = im[a]! - xi; re[a] = re[a]! + xr; im[a] = im[a]! + xi;
            }
        }
    }
}

export function nextPow2(n: number): number {
    let p = 2;
    while (p < n) p <<= 1;
    return p;
}

// WebAssembly kernel (fft-wasm.gen.mjs): the same butterflies two lanes at a time, same bits as fftJs.
interface WPlan {
    n: number;
    re: number;
    im: number;
    wr: number;
    wf: number;
    wi: number;
    rev: number;
    buf: ArrayBufferLike | null;
    vr: Float64Array;
    vi: Float64Array;
}
const WASM_MIN_N = 64;
type Kernel = (re: number, im: number, n: number, wr: number, ws: number, rev: number) => void;
let kernel: Kernel | null = null;
let mem: WebAssembly.Memory | null = null;
let top = 0;
const wplans = new Map<number, WPlan>();
try {
    const bin = Uint8Array.from(atob(FFT_WASM_BASE64), (c) => c.charCodeAt(0));
    mem = new WebAssembly.Memory({ initial: 1 });
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bin), { env: { mem } });
    kernel = inst.exports.fft as Kernel;
} catch {
    kernel = null; // no SIMD: the scalar loop gives the same results
}

function wplan(n: number): WPlan {
    let w = wplans.get(n);
    if (!w) {
        const p = plan(n);
        const at = top;
        const bytes = n * 8 * 5 + n * 4;
        top += bytes;
        if (top > mem!.buffer.byteLength) mem!.grow(Math.ceil((top - mem!.buffer.byteLength) / 65536));
        const b = mem!.buffer;
        w = { n, re: at, im: at + n * 8, wr: at + n * 16, wf: at + n * 24, wi: at + n * 32, rev: at + n * 40, buf: null, vr: p.wr, vi: p.wr };
        new Float64Array(b, w.wr, n).set(p.wr);
        new Float64Array(b, w.wf, n).set(p.wf);
        new Float64Array(b, w.wi, n).set(p.wi);
        new Uint32Array(b, w.rev, n).set(p.rev);
        wplans.set(n, w);
    }
    if (w.buf !== mem!.buffer) {
        w.buf = mem!.buffer;
        w.vr = new Float64Array(w.buf, w.re, w.n);
        w.vi = new Float64Array(w.buf, w.im, w.n);
    }
    return w;
}

/** Forward transform (e^{-i...}); `inverse` flips the sign and does not scale. */
export function fft(re: Float64Array, im: Float64Array, inverse = false): void {
    const n = re.length;
    if (kernel === null || n < WASM_MIN_N) return fftJs(re, im, inverse);
    const w = wplan(n);
    w.vr.set(re);
    w.vi.set(im);
    kernel(w.re, w.im, n, w.wr, inverse ? w.wi : w.wf, w.rev);
    re.set(w.vr);
    im.set(w.vi);
}
