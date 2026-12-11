// Streaming log-frequency spectrogram ("log-CQT") at 25 fps from 16 kHz PCM:
// Hann-windowed 1024-point STFT power -> 144-bin Gaussian-triangular log
// filterbank (24 bins/octave from C2) -> log1p(100 * mag). No normalisation.
import { fft } from "./fft.ts";

export const SAMPLE_RATE = 16_000;
export const N_FFT = 1024;
export const HOP = 640;
export const FPS = 25;
export const N_BINS = 144;
const FMIN = 65.40639132514966;
const BINS_PER_OCTAVE = 24;

interface Band {
    start: number;
    w: Float32Array;
}

function buildFilterbank(): Band[] {
    const nFreqs = N_FFT / 2 + 1;
    const df = SAMPLE_RATE / N_FFT;
    const nyq = SAMPLE_RATE / 2;
    const bands: Band[] = [];
    for (let k = 0; k < N_BINS; k++) {
        const c = FMIN * 2 ** (k / BINS_PER_OCTAVE);
        const lo = FMIN * 2 ** ((k - 1) / BINS_PER_OCTAVE);
        const hi = FMIN * 2 ** ((k + 1) / BINS_PER_OCTAVE);
        const halfW = Math.max(0.5 * (hi - lo), df);
        const loEff = Math.max(0, c - halfW);
        const hiEff = Math.min(nyq, c + halfW);
        const w = new Float64Array(nFreqs);
        let sum = 0;
        for (let f = 0; f < nFreqs; f++) {
            const freq = (nyq * f) / (nFreqs - 1);
            const up = (freq - loEff) / Math.max(c - loEff, 1e-9);
            const down = (hiEff - freq) / Math.max(hiEff - c, 1e-9);
            w[f] = Math.max(0, Math.min(up, down));
            sum += w[f]!;
        }
        let first = nFreqs;
        let last = -1;
        for (let f = 0; f < nFreqs; f++) {
            if (sum > 0) w[f] = w[f]! / sum;
            if (w[f]! > 0) {
                if (first === nFreqs) first = f;
                last = f;
            }
        }
        bands.push({ start: first, w: Float32Array.from(w.subarray(first, last + 1)) });
    }
    return bands;
}

const bands = buildFilterbank();
const window = new Float64Array(N_FFT).map((_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N_FFT - 1)));

/** Appends PCM and yields finished 144-bin columns, frame-major in one growing buffer. */
export class CqtStream {
    /** frame-major: column t occupies [t*144, (t+1)*144). */
    data = new Float32Array(N_BINS * 4096);
    frames = 0;
    private pcm = new Float32Array(SAMPLE_RATE * 8);
    private pcmStart = 0; // sample index of pcm[0]
    private pcmLen = 0;
    private total = 0;
    private re = new Float64Array(N_FFT);
    private im = new Float64Array(N_FFT);
    private power = new Float32Array(N_FFT / 2 + 1);

    get samples(): number {
        return this.total;
    }

    reset(): void {
        this.frames = 0;
        this.pcmStart = 0;
        this.pcmLen = 0;
        this.total = 0;
    }

    /** Returns the number of columns that became available. */
    push(chunk: Float32Array): number {
        if (this.pcmLen + chunk.length > this.pcm.length) {
            const grown = new Float32Array(Math.max(this.pcm.length * 2, this.pcmLen + chunk.length));
            grown.set(this.pcm.subarray(0, this.pcmLen));
            this.pcm = grown;
        }
        this.pcm.set(chunk, this.pcmLen);
        this.pcmLen += chunk.length;
        this.total += chunk.length;
        const before = this.frames;
        // Frame f spans samples [f*HOP, f*HOP + N_FFT).
        for (;;) {
            const s = this.frames * HOP - this.pcmStart;
            if (s + N_FFT > this.pcmLen) break;
            this.column(s);
            this.frames++;
        }
        // Drop consumed samples.
        const keepFrom = this.frames * HOP - this.pcmStart;
        if (keepFrom > SAMPLE_RATE * 4) {
            this.pcm.copyWithin(0, keepFrom, this.pcmLen);
            this.pcmLen -= keepFrom;
            this.pcmStart += keepFrom;
        }
        return this.frames - before;
    }

    private column(s: number): void {
        const { re, im, power } = this;
        for (let i = 0; i < N_FFT; i++) {
            re[i] = this.pcm[s + i]! * window[i]!;
            im[i] = 0;
        }
        fft(re, im);
        for (let f = 0; f <= N_FFT / 2; f++) power[f] = re[f]! * re[f]! + im[f]! * im[f]!;
        if ((this.frames + 1) * N_BINS > this.data.length) {
            const grown = new Float32Array(this.data.length * 2);
            grown.set(this.data);
            this.data = grown;
        }
        const o = this.frames * N_BINS;
        for (let b = 0; b < N_BINS; b++) {
            const { start, w } = bands[b]!;
            let acc = 0;
            for (let k = 0; k < w.length; k++) acc += w[k]! * power[start + k]!;
            this.data[o + b] = Math.log1p(acc * 100);
        }
    }
}
