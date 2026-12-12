// Run: node src/live-caught/engine/parity.check.ts [--horizon=60|inf] [dbDir] [pcm.f32] [model.onnx]
// --horizon (or LC_HORIZON) sets the pipeline's rolling window in seconds; default inf = keep everything.
// Also reports a "now" check: at every 2 s timeline emission, the song shown at the frontier vs the reference.
// --chunks=N [--lead=60] also analyses the slice as N chunks, each with lead-in from the one before and in its own
// Pipeline, stitches them like the page's worker pool does (../stitch.ts), and compares against the reference and the single stream.
// Needs engine-dev/live-caught/golden (scripts/reference_lcvt1.py) and a local copy of the lcvt1 DB.
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { CqtStream, N_BINS, SAMPLE_RATE } from "./cqt.ts";
import { type Encoded, type Encoder, createEncoder } from "./encoder.ts";
import { Lcvt1Db } from "./lcvt1.ts";
import { parseNpy, readNpz } from "./npz.ts";
import { type Aligner } from "./gpu-align.ts";
import { Pipeline } from "./pipeline.ts";
import { TRACK_FPS } from "./signals.ts";
import { align } from "./stage2.ts";
import type { Segment } from "../protocol.ts";
import { stitch } from "../stitch.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const G = join(root, "engine-dev/live-caught/golden");
const flags = process.argv.slice(2).filter((a) => a.startsWith("--"));
const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const hz = (flags.find((a) => a.startsWith("--horizon="))?.slice(10) ?? process.env.LC_HORIZON ?? "inf").toLowerCase();
const horizonS = hz === "inf" ? Infinity : Number(hz);
const chunks = Number(flags.find((a) => a.startsWith("--chunks="))?.slice(9) ?? 0);
const leadS = Number(flags.find((a) => a.startsWith("--lead="))?.slice(7) ?? 60);
const dbDir = args[0] ?? process.env.LC_DB;
const pcmPath = args[1] ?? join(G, "slice_2400_1500.f32");
const modelPath = args[2] ?? join(root, "engine-dev/live-caught/model/release_singing_uint8.onnx");
if (!dbDir) throw new Error("pass the lcvt1 DB directory (or set LC_DB)");

const bytes = (p: string) => new Uint8Array(readFileSync(p));
const pcmBytes = readFileSync(pcmPath);
const pcm = new Float32Array(pcmBytes.buffer, pcmBytes.byteOffset, pcmBytes.byteLength / 4);
const dur = pcm.length / SAMPLE_RATE;
const ref = JSON.parse(readFileSync(join(G, "ref_lcvt1.json"), "utf8"));

const openDb = () => Lcvt1Db.open(async (path, range) => {
    const b = bytes(join(dbDir, path));
    return range ? b.subarray(range[0], range[0] + range[1]) : b;
});
const db = await openDb();

const inner = await createEncoder(bytes(modelPath));
const got: Encoded[] = [];
const encMs: number[] = [];
const encoder: Encoder = {
    async encodeMany(xs) {
        const out: Encoded[] = [];
        for (const x of xs) out.push(await this.encode(x));
        return out;
    },
    async encode(x) {
        const t = performance.now();
        const e = await inner.encode(x);
        encMs.push(performance.now() - t);
        got.push({ emb: Float32Array.from(e.emb), p: e.p });
        return e;
    },
};

const pipe = new Pipeline({ db, encoder, artists: new Map(), horizonS });
const emissions: { p: number; segs: Segment[] }[] = [];
const tlMs: number[] = [];
const hopMs: number[] = [];
const t0 = performance.now();
const HOP = 2 * SAMPLE_RATE;
for (let a = 0; a < pcm.length; a += HOP) {
    const t = performance.now();
    await pipe.push(pcm.subarray(a, Math.min(pcm.length, a + HOP)));
    hopMs.push(performance.now() - t);
    const t1 = performance.now();
    const emitted = await pipe.timeline();
    tlMs.push(performance.now() - t1);
    emissions.push({ p: emitted.processed, segs: emitted.segments });
    if (process.env.LC_DUMP && [].includes(Math.round(emitted.processed))) console.log("EMIT", emitted.processed, JSON.stringify(emitted.segments.map((s) => [s.start_s, s.end_s, s.label.slice(0, 4)])));
}
await pipe.flush();
const tl = await pipe.timeline();
const totalMs = performance.now() - t0;

// CQT against the reference frontend, on its own stream so the pipeline's copy is untouched.
const cq = new CqtStream();
cq.push(pcm);
const refCqt = parseNpy(bytes(join(G, "cqt.npy")));
const T = refCqt.shape[1]!;
const rc = refCqt.data as Float32Array;
let cqtMax = 0;
for (let t = 0; t < Math.min(T, cq.frames); t++)
    for (let f = 0; f < N_BINS; f++) cqtMax = Math.max(cqtMax, Math.abs(cq.data[t * N_BINS + f]! - rc[f * T + t]!));

const npz = await readNpz(readFileSync(join(G, "enc_ort_release.npz")).buffer.slice(0) as ArrayBuffer);
const re = npz.emb!.data as Float32Array;
const rp = npz.p!.data as Float32Array;
if (got.length !== rp.length) throw new Error(`shingles ${got.length} != ${rp.length}`);
let cosMin = 1;
let pMax = 0;
for (let k = 0; k < got.length; k++) {
    let d = 0;
    for (let j = 0; j < 128; j++) d += got[k]!.emb[j]! * re[k * 128 + j]!;
    cosMin = Math.min(cosMin, d);
    pMax = Math.max(pMax, Math.abs(got[k]!.p - rp[k]!));
}

// Timeline on a 0.1 s grid.
const labelAt = (segs: { start_s: number; end_s: number; label: string }[], t: number) => {
    for (const s of segs) if (t >= s.start_s && t < s.end_s) return s.label;
    return "?";
};
const want = (ref.ranges_refined as { start_s: number; end_s: number; label: string }[]).map((r) => ({
    ...r,
    label: r.label === "Not Singing" ? "not_singing" : r.label === "Unknown Song" ? "unknown_song" : r.label,
}));
const have = tl.segments.map((s) => ({ ...s, label: s.label === "song" ? s.songId! : s.label }));
let agree = 0;
const N = Math.floor(dur * 10);
for (let i = 0; i < N; i++) if (labelAt(want, i / 10 + 0.05) === labelAt(have, i / 10 + 0.05)) agree++;
if (process.env.LC_DUMP) { for (const s of tl.segments) console.log(s.start_s, s.end_s, s.label, s.songId?.slice(0,8), s.songPos_s); for (const r of want) console.log("ref", r.start_s, r.end_s, r.label.slice(0,8)); }
// Boundary errors of every reference song and of every Unknown Song, matched by label and overlap.
const bErr: string[] = [];
const bs: number[] = [];
const be: number[] = [];
for (const r of want) {
    if (r.label === "not_singing") continue;
    const m = have.filter((h) => h.label === r.label && h.end_s > r.start_s && h.start_s < r.end_s).sort((a, b) => b.end_s - b.start_s - (a.end_s - a.start_s))[0];
    if (!m) { bErr.push(`${r.label.slice(0, 8)} missing`); continue; }
    bs.push(Math.abs(m.start_s - r.start_s));
    be.push(Math.abs(m.end_s - r.end_s));
    bErr.push(`${r.label.slice(0, 8)} start ${(m.start_s - r.start_s).toFixed(1)} end ${(m.end_s - r.end_s).toFixed(1)}`);
}

const ids = (xs: { label: string }[]) => xs.map((x) => x.label).filter((l) => l.length > 20);
const idsOk = ids(want).join() === ids(have).join();

// Reference song positions from the Python observations: segStart - median(startS - offsetS) over its tracked steps.
const median = (xs: number[]) => {
    const s = [...xs].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};
let posWorst = 0;
const posRows: string[] = [];
for (const s of tl.segments) {
    if (s.label !== "song") continue;
    const xs: number[] = [];
    ref.steps.forEach((st: { t: number; c: number }, i: number) => {
        const o = ref.per_ctx[i][String(st.c)];
        if (st.t >= s.start_s && st.t < s.end_s && o.sid === s.songId && o.tracked) xs.push(st.t - o.offset_s);
    });
    const exp = Math.max(0, s.start_s - median(xs));
    const d = Math.abs(exp - s.songPos_s!);
    posWorst = Math.max(posWorst, d);
    posRows.push(`${s.songId!.slice(0, 8)} ts=${s.songPos_s} ref=${exp.toFixed(1)}`);
}

// "Now" check: what the page would show at each emission vs the reference at that time.
interface Now {
    label: string;
    pos: number | null;
}
const refRanges = want as { start_s: number; end_s: number; label: string }[];
const refStart = refRanges.map((r) => {
    const xs: number[] = [];
    ref.steps.forEach((st: { t: number; c: number }, i: number) => {
        const o = ref.per_ctx[i][String(st.c)];
        if (st.t >= r.start_s && st.t < r.end_s && o.sid === r.label && o.tracked) xs.push(st.t - o.offset_s);
    });
    return xs.length ? median(xs) : null;
});
const recent = <T extends { label: string; end: number }>(xs: T[], p: number): T | undefined => {
    for (let i = xs.length - 1; i >= 0; i--) if (xs[i]!.label !== "not_singing" && xs[i]!.end >= p - 10) return xs[i];
    return undefined;
};
const nowRef = (p: number): Now => {
    const rs = refRanges.map((r, i) => ({ ...r, i, end: Math.min(r.end_s, p) })).filter((r) => r.start_s < p);
    const r = recent(rs, p);
    if (!r) return { label: "none", pos: null };
    const st = refStart[r.i];
    return { label: r.label, pos: r.label.length > 20 && st !== null ? Math.max(0, p - st!) : null };
};
const nowGot = (p: number, segs: Segment[]): Now => {
    const rs = segs.map((x) => ({ ...x, end: x.end_s }));
    const r = recent(rs, p);
    if (!r) return { label: "none", pos: null };
    return r.label === "song" ? { label: r.songId!, pos: r.songPos_s! + (p - r.start_s) } : { label: r.label, pos: null };
};
let nowAgree = 0;
let nowPosWorst = 0;
let nowPosN = 0;
const nowMiss: string[] = [];
for (const e of emissions) {
    const a = nowGot(e.p, e.segs);
    const b = nowRef(e.p);
    if (a.label === b.label) {
        nowAgree++;
        if (a.pos !== null && b.pos !== null) {
            nowPosN++;
            nowPosWorst = Math.max(nowPosWorst, Math.abs(a.pos - b.pos));
        }
    } else nowMiss.push(`${e.p.toFixed(0)}s got=${a.label.slice(0, 8)} ref=${b.label.slice(0, 8)}`);
}

hopMs.sort((a, b) => a - b);
encMs.sort((a, b) => a - b);
const q = (xs: number[], p: number) => xs[Math.min(xs.length - 1, Math.floor(xs.length * p))]!;
console.log(`horizon             ${horizonS} s`);
console.log(`slice ${dur.toFixed(0)} s, shingles ${got.length}, segments ${tl.segments.length}`);
console.log(`cqt max|diff|        ${cqtMax.toExponential(2)}`);
console.log(`embedding cosine min ${cosMin.toFixed(6)}`);
console.log(`singing max|dp|      ${pMax.toExponential(2)}`);
console.log(`timeline agreement   ${((100 * agree) / N).toFixed(2)}% on a 0.1 s grid`);
console.log(`song ids             ${idsOk ? "identical" : "DIFFER"}  ts=[${ids(have).map((s) => s.slice(0, 8))}] ref=[${ids(want).map((s) => s.slice(0, 8))}]`);
console.log(`boundary errors      start max ${Math.max(0, ...bs).toFixed(2)} s, end max ${Math.max(0, ...be).toFixed(2)} s  [${bErr.join("; ")}]`);
console.log(`songPos_s worst diff ${posWorst.toFixed(2)} s  (${posRows.join("; ")})`);
console.log(`now check           ${((100 * nowAgree) / emissions.length).toFixed(2)}% of ${emissions.length} emissions agree on the label; worst position error ${nowPosWorst.toFixed(2)} s over ${nowPosN} song emissions`);
if (nowMiss.length) console.log(`now mismatches       ${nowMiss.length}: ${nowMiss.slice(0, 40).join("; ")}`);
console.log(`timeline() per call  first10 median ${q(tlMs.slice(0, 10).sort((a, b) => a - b), 0.5).toFixed(1)} ms, last10 median ${q(tlMs.slice(-10).sort((a, b) => a - b), 0.5).toFixed(1)} ms`);
console.log(`per 2 s hop          median ${q(hopMs, 0.5).toFixed(0)} ms, p95 ${q(hopMs, 0.95).toFixed(0)} ms, max ${hopMs[hopMs.length - 1]!.toFixed(0)} ms`);
console.log(`encoder per shingle  median ${q(encMs, 0.5).toFixed(1)} ms, p95 ${q(encMs, 0.95).toFixed(1)} ms`);
console.log(`total                ${(totalMs / 1000).toFixed(1)} s for ${dur.toFixed(0)} s of audio`);
if (chunks > 1) {
    const labelOf = (x: { label: string; songId?: string }) => (x.label === "song" ? x.songId! : x.label);
    const lanes = [];
    const tChunk = performance.now();
    for (let i = 0; i < chunks; i++) {
        const keepStart = Math.floor((i * dur) / chunks / 4) * 4;
        const keepEnd = i === chunks - 1 ? Infinity : Math.floor(((i + 1) * dur) / chunks / 4) * 4;
        const from = Math.max(0, keepStart - leadS);
        const part = pcm.subarray(from * SAMPLE_RATE, Math.min(pcm.length, Number.isFinite(keepEnd) ? keepEnd * SAMPLE_RATE : pcm.length));
        const p = new Pipeline({ db: await openDb(), encoder: inner, artists: new Map(), horizonS });
        for (let a = 0; a < part.length; a += HOP) {
            await p.push(part.subarray(a, Math.min(part.length, a + HOP)));
            await p.timeline();
        }
        await p.flush();
        const t = await p.timeline();
        if (process.env.LC_DUMP) console.log("raw", i, JSON.stringify(t.segments.map((x) => [x.start_s, x.end_s, x.label, x.songId?.slice(0, 6)])));
        lanes.push({ origin: from, keepStart, keepEnd, segments: t.segments, frozen: [] });
        console.log(`chunk ${i}: keep [${keepStart}, ${keepEnd}) analysed from ${from} s, ${t.segments.length} segments`);
    }
    const st = stitch(lanes);
    const sh = st.map((x) => ({ ...x, label: labelOf(x) }));
    let ag = 0;
    let agSingle = 0;
    for (let i = 0; i < N; i++) {
        const t = i / 10 + 0.05;
        if (labelAt(want, t) === labelAt(sh, t)) ag++;
        if (labelAt(have, t) === labelAt(sh, t)) agSingle++;
    }
    const cids = ids(sh);
    const cb: string[] = [];
    const cs: number[] = [];
    const ce: number[] = [];
    for (const r of want) {
        if (r.label === "not_singing") continue;
        const m = sh.filter((h) => h.label === r.label && h.end_s > r.start_s && h.start_s < r.end_s).sort((a, b) => b.end_s - b.start_s - (a.end_s - a.start_s))[0];
        if (!m) { cb.push(`${r.label.slice(0, 8)} missing`); continue; }
        cs.push(Math.abs(m.start_s - r.start_s));
        ce.push(Math.abs(m.end_s - r.end_s));
        cb.push(`${r.label.slice(0, 8)} start ${(m.start_s - r.start_s).toFixed(1)} end ${(m.end_s - r.end_s).toFixed(1)}`);
    }
    // segments the chunk edges cut: how their stitched edges differ from the single stream's
    const edges = lanes.slice(1).map((l) => l.keepStart);
    const cutRows: string[] = [];
    for (const e of edges) {
        const a = have.find((h) => h.start_s < e && h.end_s > e);
        const b = sh.find((h) => h.start_s < e + 0.01 && h.end_s > e - 0.01 && h.label === a?.label);
        cutRows.push(`edge ${e}s: single ${a ? `${a.label.slice(0, 8)} [${a.start_s}, ${a.end_s}]` : "none"}; chunked ${b ? `${b.label.slice(0, 8)} [${b.start_s}, ${b.end_s}]` : "none"}`);
    }
    let worstEdge = 0;
    for (const h of have) {
        if (h.label === "not_singing") continue;
        const m = sh.filter((x) => x.label === h.label && x.end_s > h.start_s && x.start_s < h.end_s)[0];
        if (m) worstEdge = Math.max(worstEdge, Math.abs(m.start_s - h.start_s), Math.abs(m.end_s - h.end_s));
    }
    console.log(`-- chunked: ${chunks} chunks, lead-in ${leadS} s, horizon ${horizonS}, ${((performance.now() - tChunk) / 1000).toFixed(1)} s`);
    console.log(`chunked segments     ${sh.length} (single stream ${have.length})`);
    console.log(`chunked vs reference ${((100 * ag) / N).toFixed(2)}% on a 0.1 s grid; song ids ${cids.join() === ids(want).join() ? "identical" : "DIFFER"} ts=[${cids.map((x) => x.slice(0, 8))}]`);
    console.log(`chunked vs single    ${((100 * agSingle) / N).toFixed(2)}% on a 0.1 s grid; worst song edge diff ${worstEdge.toFixed(2)} s`);
    console.log(`chunked boundary err start max ${Math.max(0, ...cs).toFixed(2)} s, end max ${Math.max(0, ...ce).toFixed(2)} s  [${cb.join("; ")}]`);
    for (const r of cutRows) console.log(r);
    if (process.env.LC_DUMP) for (const x of st) console.log("chunked", x.start_s, x.end_s, x.label, x.songId?.slice(0, 8), x.songPos_s);
    if (cids.join() !== ids(want).join() || (100 * ag) / N < 99) {
        console.log("CHUNKED PARITY FAIL");
        process.exitCode = 1;
    }
}
// Bulk mode (the GPU-aligner lanes' path): the same audio through hop-by-hop `push` and through `pushBulk` with an
// aligner that answers from the CPU `align` must give the same timeline after every hop; and an aligner that fails
// mid-run must still end in the same final timeline (the pipeline drops it and aligns on the CPU).
{
    const part = pcm.subarray(0, Math.min(pcm.length, 240 * SAMPLE_RATE));
    const cpuAligner = (failFrom: number): { aligner: Aligner; requests: () => number } => {
        let n = 0;
        return {
            requests: () => n,
            aligner: {
                async align(queries, jobs) {
                    if (n++ >= failFrom) throw new Error("stub aligner failure");
                    const res = new Float32Array(jobs.length * 4).fill(NaN);
                    jobs.forEach((j, i) => {
                        const r = db.track(j.aid);
                        if (!r) return;
                        const a = align(queries[j.q]!, r, j.coarse, j.radius);
                        res.set([a.combinedScore, a.peakZ, a.offsetS * TRACK_FPS, a.semitone], 4 * i);
                    });
                    return res;
                },
            },
        };
    };
    const fresh = async (aligner?: Aligner, onAlignerError?: (e: unknown) => void) => new Pipeline({ db: await openDb(), encoder: inner, artists: new Map(), horizonS, aligner, onAlignerError });
    const hopRun = await fresh();
    const hopTls: string[] = [];
    for (let a = 0; a < part.length; a += HOP) {
        await hopRun.push(part.subarray(a, Math.min(part.length, a + HOP)));
        hopTls.push(JSON.stringify((await hopRun.timeline()).segments));
    }
    await hopRun.flush();
    const hopFinal = JSON.stringify((await hopRun.timeline()).segments);
    const bulkRun = async (failFrom: number) => {
        const stub = cpuAligner(failFrom);
        let failed = 0;
        const p = await fresh(stub.aligner, () => failed++);
        const tls: string[] = [];
        for (let a = 0; a < part.length; a += 30 * SAMPLE_RATE) await p.pushBulk(part.subarray(a, Math.min(part.length, a + 30 * SAMPLE_RATE)), async () => void tls.push(JSON.stringify((await p.timeline()).segments)));
        await p.flush();
        return { tls, final: JSON.stringify((await p.timeline()).segments), requests: stub.requests(), failed };
    };
    const bulk = await bulkRun(Infinity);
    let diff = 0;
    for (let i = 0; i < hopTls.length; i++) if (hopTls[i] !== bulk.tls[i]) diff++;
    const bulkOk = bulk.tls.length === hopTls.length && diff === 0 && bulk.final === hopFinal && bulk.requests > 0;
    console.log(`bulk vs hop-by-hop   ${bulkOk ? "identical" : "DIFFER"}: ${bulk.tls.length}/${hopTls.length} per-hop timelines, ${diff} differ, ${bulk.requests} aligner requests`);
    const bad = await bulkRun(Math.max(0, bulk.requests - 1));
    const badOk = bad.failed === 1 && bad.final === hopFinal;
    console.log(`aligner fails last   ${badOk ? "final timeline identical" : "DIFFERS"}: ${bad.failed} failure(s) reported, final timeline ${bad.final === hopFinal ? "equals" : "differs from"} the hop-by-hop one`);
    if (!bulkOk || !badOk) {
        console.log("BULK PARITY FAIL");
        process.exitCode = 1;
    }
}
if ((100 * agree) / N < 99 || !idsOk || posWorst > 1 || cosMin < 0.999) {
    console.log("PARITY FAIL");
    process.exitCode = 1;
}
