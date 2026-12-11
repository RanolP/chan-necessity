// Stand-in detection worker for developing the page side before the real
// engine (worker/main.ts) exists. It speaks protocol.ts: checks what `load`
// carries, answers `ready`, and emits a plausible `timeline` for every 2 s of
// PCM it receives (a repeating 60 s pattern: 10 s talk, 30 s a known song,
// 10 s an unknown song, 10 s talk). Plain JS in a string, run from a Blob URL.
export const STUB_WORKER_SOURCE = `
"use strict";
const SR = 16000;
const PATTERN = [
  [0, 10, "not_singing"],
  [10, 40, "song"],
  [40, 50, "unknown_song"],
  [50, 60, "not_singing"],
];
let processed = 0;
let sinceEmit = 0;
let loaded = false;
function segments(upTo) {
  const out = [];
  for (let base = 0; base < upTo; base += 60) {
    for (const [a, b, label] of PATTERN) {
      const start = base + a;
      if (start >= upTo) break;
      const seg = { start_s: start, end_s: Math.min(base + b, upTo), label };
      if (label === "song") Object.assign(seg, { songId: "00000000-0000-4000-8000-000000000000", title: "스텁 노래", artist: "스텁 가수", semitone: 0 });
      out.push(seg);
    }
  }
  return out;
}
function emit(final) {
  postMessage({ type: "timeline", segments: segments(processed), settledUntil: Math.max(0, processed - 5), processed, final });
}
onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "load") {
    const problems = [];
    if (!(m.model instanceof ArrayBuffer)) problems.push("model");
    if (!(m.db instanceof ArrayBuffer)) problems.push("db");
    if (!(m.hub instanceof ArrayBuffer)) problems.push("hub");
    if (typeof m.works !== "string") problems.push("works");
    if (problems.length) return postMessage({ type: "error", message: "stub: bad load, missing " + problems.join(",") });
    loaded = true;
    postMessage({ type: "log", level: "info", message: "stub load {model} {db} {hub} {works}", props: { model: m.model.byteLength, db: m.db.byteLength, hub: m.hub.byteLength, works: m.works.length } });
    postMessage({ type: "ready", songs: m.works.split("\\n").filter(Boolean).length });
  } else if (!loaded) {
    postMessage({ type: "error", message: "stub: " + m.type + " before load" });
  } else if (m.type === "pcm") {
    processed = Math.max(processed, m.t0 + m.pcm.length / SR);
    sinceEmit += m.pcm.length / SR;
    if (sinceEmit >= 2) {
      sinceEmit = 0;
      emit(false);
    }
  } else if (m.type === "reset") {
    processed = 0;
    sinceEmit = 0;
    emit(false);
  } else if (m.type === "flush") {
    emit(true);
  }
};
`;
