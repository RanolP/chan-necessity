// Run: node --expose-gc src/live-caught/engine/memory.check.ts [--hours=3] [--horizon=60|inf] dbDir
// Loops the golden slice through a Pipeline as a long stream, one 2 s hop at a time with a timeline per hop
// (as the worker does), and prints heap, CQT buffer and timeline() cost at each hour mark.
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { SAMPLE_RATE } from "./cqt.ts";
import { createEncoder } from "./encoder.ts";
import { Lcvt1Db } from "./lcvt1.ts";
import { Pipeline } from "./pipeline.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const flag = (n: string) => process.argv.find((a) => a.startsWith(`--${n}=`))?.slice(n.length + 3);
const hours = Number(flag("hours") ?? 3);
const hz = (flag("horizon") ?? "60").toLowerCase();
const dbDir = process.argv.slice(2).find((a) => !a.startsWith("--")) ?? process.env.LC_DB;
if (!dbDir) throw new Error("pass the lcvt1 DB directory (or set LC_DB)");

const bytes = (p: string) => new Uint8Array(readFileSync(p));
const raw = readFileSync(join(root, "engine-dev/live-caught/golden/slice_2400_1500.f32"));
const slice = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const db = await Lcvt1Db.open(async (path, range) => {
    const b = bytes(join(dbDir, path));
    return range ? b.subarray(range[0], range[0] + range[1]) : b;
});
const encoder = await createEncoder(bytes(join(root, "engine-dev/live-caught/model/release_singing_uint8.onnx")));
const pipe = new Pipeline({ db, encoder, artists: new Map(), horizonS: hz === "inf" ? Infinity : Number(hz) });
const internals = pipe as unknown as { cqt: { data: Float32Array; frames: number; base: number }; features: { bytes: number; length: number } };

const HOP = 2 * SAMPLE_RATE;
const total = hours * 3600;
const marks = new Set(Array.from({ length: Math.floor(hours) }, (_, h) => (h + 1) * 3600));
const tlMs: number[] = [];
const mb = (n: number) => (n / 1048576).toFixed(0);
const med = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1]!.toFixed(1);
let pos = 0;
for (let t = 0; t < total; t += 2) {
    const chunk = new Float32Array(HOP);
    for (let i = 0; i < HOP; i++) chunk[i] = slice[(pos + i) % slice.length]!;
    pos = (pos + HOP) % slice.length;
    await pipe.push(chunk);
    const t0 = performance.now();
    const tl = await pipe.timeline();
    tlMs.push(performance.now() - t0);
    if (t + 2 === 300 || marks.has(t + 2)) {
        (globalThis as { gc?: () => void }).gc?.();
        const m = process.memoryUsage();
        const c = internals.cqt;
        const last = tlMs.slice(-30);
        console.log(
            `t=${((t + 2) / 3600).toFixed(2)} h  heapUsed ${mb(m.heapUsed)} MB  rss ${mb(m.rss)} MB  cqt.data ${c.data.length} floats (${mb(c.data.byteLength)} MB) held ${c.frames - c.base} of ${c.frames} frames  compact store ${(internals.features.bytes / 1048576).toFixed(1)} MB (${internals.features.length} rows)  segments ${tl.segments.length}  timeline() median of last 30: ${med(last)} ms`,
        );
    }
}
console.log(`timeline() first 30 calls median ${med(tlMs.slice(0, 30))} ms, last 30 median ${med(tlMs.slice(-30))} ms`);
