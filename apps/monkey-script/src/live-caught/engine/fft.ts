// In-place iterative radix-2 complex FFT on split re/im Float64 arrays,
// with per-size twiddle and bit-reversal tables.

interface Plan {
    n: number;
    cos: Float64Array;
    sin: Float64Array;
    rev: Uint32Array;
}
const plans = new Map<number, Plan>();

export function plan(n: number): Plan {
    let p = plans.get(n);
    if (p) return p;
    if (n < 2 || (n & (n - 1)) !== 0) throw new Error(`fft: size ${n} is not a power of two`);
    const cos = new Float64Array(n >> 1);
    const sin = new Float64Array(n >> 1);
    for (let i = 0; i < n >> 1; i++) {
        cos[i] = Math.cos((2 * Math.PI * i) / n);
        sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    const bits = Math.log2(n);
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        let r = 0;
        for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
        rev[i] = r;
    }
    p = { n, cos, sin, rev };
    plans.set(n, p);
    return p;
}

/** Forward transform (e^{-i...}); `inverse` flips the sign and does not scale. */
export function fft(re: Float64Array, im: Float64Array, inverse = false): void {
    const { n, cos, sin, rev } = plan(re.length);
    for (let i = 0; i < n; i++) {
        const j = rev[i]!;
        if (j > i) {
            let t = re[i]!;
            re[i] = re[j]!;
            re[j] = t;
            t = im[i]!;
            im[i] = im[j]!;
            im[j] = t;
        }
    }
    const sgn = inverse ? 1 : -1;
    for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1;
        const step = n / size;
        for (let s = 0; s < n; s += size) {
            for (let k = 0, w = 0; k < half; k++, w += step) {
                const wr = cos[w]!;
                const wi = sgn * sin[w]!;
                const a = s + k;
                const b = a + half;
                const xr = re[b]! * wr - im[b]! * wi;
                const xi = re[b]! * wi + im[b]! * wr;
                re[b] = re[a]! - xr;
                im[b] = im[a]! - xi;
                re[a] = re[a]! + xr;
                im[a] = im[a]! + xi;
            }
        }
    }
}

export function nextPow2(n: number): number {
    let p = 2;
    while (p < n) p <<= 1;
    return p;
}
