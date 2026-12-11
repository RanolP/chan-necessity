// Run: node engine-dev/live-caught/scripts/ort_latency.mjs [model.onnx]
import * as ort from "onnxruntime-web";
import { readFileSync } from "node:fs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const path = process.argv[2] ?? "engine-dev/live-caught/model/live_caught_v0.6.0_int8_singing.onnx";
const s = await ort.InferenceSession.create(readFileSync(path), { executionProviders: ["wasm"] });
for (const n of [1, 4]) {
  const x = new ort.Tensor("float32", Float32Array.from({ length: n * 144 * 200 }, () => Math.random() - 0.5), [n, 1, 144, 200]);
  for (let i = 0; i < 3; i++) await s.run({ cqt: x });
  const ts = [];
  for (let i = 0; i < 20; i++) { const t = performance.now(); await s.run({ cqt: x }); ts.push((performance.now() - t) / n); }
  ts.sort((a, b) => a - b);
  console.log(`batch ${n}: median ${ts[10].toFixed(1)} ms/shingle, p95 ${ts[19].toFixed(1)}`);
}
