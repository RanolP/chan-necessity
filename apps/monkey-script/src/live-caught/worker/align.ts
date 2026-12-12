// The VOD's Stage-2 aligner on the GPU. Built as its own ESM bundle (see tsdown.config.ts).
//
// Stage-2 is a cross-correlation of a query track (<= 24 s at 5 fps, 28 channels) against a window of a
// reference track over 12 key shifts, fused as z-scores (engine/stage2.ts). The lanes ask for every
// alignment their next tracker steps may need; this worker computes them as a direct correlation, one
// workgroup per alignment, and hands the table back. The reference tracks are read from the lcvt1 DB
// here (so a lane never ships them) and kept on the GPU in one pool.
import { Lcvt1Db, SONG_AID_STRIDE } from "../engine/lcvt1.ts";
import { httpSource } from "../engine/http-source.ts";
import { alignWindow } from "../engine/stage2.ts";
import { CH } from "../engine/signals.ts";
import type { AlignReply, AlignRequest } from "../engine/gpu-align.ts";

export type AlignInit = { type: "init"; dbBase: string };
export type AlignIn = AlignInit | { type: "port"; port: MessagePort };
export type AlignOut = { type: "ready"; adapter: string; limits: string } | { type: "error"; message: string };

const WGSL = /* wgsl */ `
struct Job { qOff: u32, tq: u32, rOff: u32, lo: u32, L: u32, scr: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> qd: array<f32>;
@group(0) @binding(1) var<storage, read> rd: array<f32>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;
@group(0) @binding(3) var<storage, read_write> scr: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;
var<workgroup> redv: array<f32, 256>;
var<workgroup> redi: array<u32, 256>;

fn wsum(v: f32, tid: u32) -> f32 {
  redv[tid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) { redv[tid] = redv[tid] + redv[tid + s]; }
    workgroupBarrier();
  }
  let r = redv[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let j = jobs[wid.x];
  let L = j.L;
  let tq = j.tq;
  let L12 = 12u * L;
  let total = 25u * L;
  let inv = 1.0 / f32(tq);
  for (var idx = tid; idx < total; idx += 256u) {
    var acc = 0.0;
    if (idx < 24u * L) {
      let g = idx / L12;
      let rem = idx - g * L12;
      let s = rem / L;
      let lag = rem - s * L;
      let h = (s + 6u) % 12u;
      let gb = g * 12u;
      for (var t = 0u; t < tq; t++) {
        let qb = j.qOff + t * 28u + gb;
        let rb = j.rOff + (j.lo + lag + t) * 28u + gb;
        for (var c = 0u; c < 12u; c++) {
          var cc = c + h;
          if (cc >= 12u) { cc -= 12u; }
          acc += qd[qb + c] * rd[rb + cc];
        }
      }
      scr[j.scr + idx] = acc * inv;
    } else {
      let lag = idx - 24u * L;
      for (var t = 0u; t < tq; t++) {
        let qb = j.qOff + t * 28u + 24u;
        let rb = j.rOff + (j.lo + lag + t) * 28u + 24u;
        for (var c = 0u; c < 4u; c++) { acc += qd[qb + c] * rd[rb + c]; }
      }
      scr[j.scr + idx] = acc * inv * 0.25;
    }
  }
  storageBarrier();
  workgroupBarrier();

  var mean: array<f32, 3>;
  var sd: array<f32, 3>;
  for (var gi = 0u; gi < 3u; gi++) {
    var off = j.scr;
    var n = L12;
    if (gi == 1u) { off += L12; }
    if (gi == 2u) { off += 24u * L; n = L; }
    var p = 0.0;
    for (var i = tid; i < n; i += 256u) { p += scr[off + i]; }
    let m = wsum(p, tid) / f32(n);
    var v = 0.0;
    for (var i = tid; i < n; i += 256u) { let d = scr[off + i] - m; v += d * d; }
    let vv = wsum(v, tid) / f32(n);
    mean[gi] = m;
    sd[gi] = sqrt(vv) + 1e-5;
  }

  var best = -3.0e38;
  var bi = 0xffffffffu;
  for (var i = tid; i < L12; i += 256u) {
    let lag = i % L;
    let z = 0.45 * (scr[j.scr + i] - mean[0]) / sd[0]
          + 0.35 * (scr[j.scr + L12 + i] - mean[1]) / sd[1]
          + 0.2 * (scr[j.scr + 24u * L + lag] - mean[2]) / sd[2];
    if (z > best) { best = z; bi = i; }
  }
  redv[tid] = best;
  redi[tid] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      let ov = redv[tid + s];
      let oi = redi[tid + s];
      if (ov > redv[tid] || (ov == redv[tid] && oi < redi[tid])) { redv[tid] = ov; redi[tid] = oi; }
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let i = redi[0];
    let s = i / L;
    let lag = i - s * L;
    let b = scr[j.scr + i];
    let d = scr[j.scr + L12 + i];
    let o = scr[j.scr + 24u * L + lag];
    outp[4u * wid.x] = 0.45 * b + 0.35 * d + 0.2 * max(0.0, o);
    outp[4u * wid.x + 1u] = redv[0];
    outp[4u * wid.x + 2u] = f32(lag);
    outp[4u * wid.x + 3u] = f32(s);
  }
}
`;

/** Floats of scratch a group may use, reference-pool size (floats), alignments and MACs per dispatch. */
const SCR_MAX = 24 * 1024 * 1024;
const POOL_MAX = 64 * 1024 * 1024;
const GROUP_JOBS = 16384;
const GROUP_MACS = 3e10;

interface Item {
    req: Req;
    k: number;
    aid: number;
    tq: number;
    lo: number;
    L: number;
    rT: number;
    track: Float32Array;
}
interface Req {
    msg: AlignRequest;
    port: MessagePort;
    res: Float32Array;
}

let device: GPUDevice;
let pipeline: GPUComputePipeline;
let pool: GPUBuffer;
let db: Lcvt1Db;
const poolAt = new Map<number, number>();
let poolUsed = 0;

async function dispatch(group: Item[]): Promise<void> {
    // queries used by the group, each once
    const qAt = new Map<AlignRequest, Map<number, number>>();
    let qFloats = 0;
    for (const it of group) {
        let m = qAt.get(it.req.msg);
        if (!m) qAt.set(it.req.msg, (m = new Map()));
        const qi = it.req.msg.qIdx[it.k]!;
        if (!m.has(qi)) {
            m.set(qi, qFloats);
            qFloats += it.tq * CH;
        }
    }
    const qAll = new Float32Array(Math.max(4, qFloats));
    for (const [msg, m] of qAt) {
        const off = new Int32Array(msg.qT.length);
        let a = 0;
        for (let i = 0; i < off.length; i++) {
            off[i] = a;
            a += msg.qT[i]! * CH;
        }
        for (const [qi, at] of m) qAll.set(msg.queries.subarray(off[qi]!, off[qi]! + msg.qT[qi]! * CH), at);
    }
    const n = group.length;
    const jobs = new Uint32Array(n * 8);
    let scr = 0;
    group.forEach((it, i) => {
        const qOff = qAt.get(it.req.msg)!.get(it.req.msg.qIdx[it.k]!)!;
        jobs.set([qOff, it.tq, poolAt.get(it.aid)!, it.lo, it.L, scr, 0, 0], i * 8);
        scr += 25 * it.L;
    });
    const mk = (size: number, usage: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    const S = GPUBufferUsage.STORAGE;
    const qBuf = mk(qAll.byteLength, S | GPUBufferUsage.COPY_DST);
    const jBuf = mk(jobs.byteLength, S | GPUBufferUsage.COPY_DST);
    const sBuf = mk(scr * 4, S);
    const oBuf = mk(n * 16, S | GPUBufferUsage.COPY_SRC);
    const rBuf = mk(n * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(qBuf, 0, qAll);
    device.queue.writeBuffer(jBuf, 0, jobs);
    const bind = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [qBuf, pool, jBuf, sBuf, oBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(n);
    pass.end();
    enc.copyBufferToBuffer(oBuf, 0, rBuf, 0, n * 16);
    device.queue.submit([enc.finish()]);
    await rBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rBuf.getMappedRange().slice(0, n * 16));
    rBuf.unmap();
    for (const b of [qBuf, jBuf, sBuf, oBuf, rBuf]) b.destroy();
    group.forEach((it, i) => {
        const r = it.req.res;
        r[4 * it.k] = out[4 * i]!;
        r[4 * it.k + 1] = out[4 * i + 1]!;
        r[4 * it.k + 2] = it.lo + out[4 * i + 2]!; // frames: the lane divides, as the CPU does
        r[4 * it.k + 3] = 6 - out[4 * i + 3]!;
    });
}

async function process(reqs: Req[]): Promise<void> {
    const songs = new Set<number>();
    for (const r of reqs) for (const aid of r.msg.aid) songs.add(Math.floor(aid / SONG_AID_STRIDE));
    await db.ensureSongs(songs);
    const items: Item[] = [];
    for (const req of reqs) {
        const { msg } = req;
        req.res = new Float32Array(msg.aid.length * 4);
        for (let k = 0; k < msg.aid.length; k++) {
            const aid = msg.aid[k]!;
            const r = db.track(aid);
            if (!r) {
                req.res.fill(NaN, 4 * k, 4 * k + 4);
                continue;
            }
            const tq = msg.qT[msg.qIdx[k]!]!;
            if (r.t < tq + 2) continue; // ZERO_ALIGN: zeros
            const c = msg.coarse[k]!;
            const [lo, hi] = alignWindow(tq, r.t, Number.isNaN(c) ? null : c, msg.radius[k]!);
            items.push({ req, k, aid, tq, lo, L: hi - lo + 1, rT: r.t, track: r.data });
        }
    }
    let cur: Item[] = [];
    let scr = 0;
    let macs = 0;
    const flush = async () => {
        if (cur.length) await dispatch(cur);
        cur = [];
        scr = 0;
        macs = 0;
    };
    for (const it of items) {
        const need = it.rT * CH;
        if (need > POOL_MAX) throw new Error("reference track larger than the pool");
        for (;;) {
            const add = poolAt.has(it.aid) ? 0 : need;
            if (poolUsed + add > POOL_MAX) {
                await flush();
                poolAt.clear();
                poolUsed = 0;
                continue;
            }
            if (cur.length && (scr + 25 * it.L > SCR_MAX || cur.length >= GROUP_JOBS || macs > GROUP_MACS)) {
                await flush();
                continue;
            }
            break;
        }
        if (!poolAt.has(it.aid)) {
            device.queue.writeBuffer(pool, poolUsed * 4, it.track.buffer as ArrayBuffer, it.track.byteOffset, it.rT * CH * 4);
            poolAt.set(it.aid, poolUsed);
            poolUsed += it.rT * CH;
        }
        cur.push(it);
        scr += 25 * it.L;
        macs += it.L * it.tq * 292;
    }
    await flush();
    for (const r of reqs) r.port.postMessage({ id: r.msg.id, res: r.res } satisfies AlignReply, [r.res.buffer]);
}

const pending: Req[] = [];
let running = false;
async function pump(): Promise<void> {
    if (running || !device) return;
    running = true;
    try {
        while (pending.length) {
            const take = pending.splice(0, pending.length);
            try {
                await process(take);
            } catch (error) {
                const message = error instanceof Error ? error.message : String(error);
                for (const r of take) r.port.postMessage({ id: r.msg.id, res: new Float32Array(0), error: message } satisfies AlignReply);
            }
        }
    } finally {
        running = false;
    }
}

const post = (m: AlignOut) => self.postMessage(m);

async function init(m: AlignInit): Promise<void> {
    try {
        const adapter = await navigator.gpu?.requestAdapter();
        if (!adapter) throw new Error("no WebGPU adapter");
        const want = Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize, 512 * 1024 * 1024);
        // the reference pool is bound whole: a smaller limit makes the bind group invalid and every alignment would read back as zeros
        if (want < POOL_MAX * 4) throw new Error(`adapter storage limit ${want} is below the ${POOL_MAX * 4} the reference pool needs`);
        device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: want, maxBufferSize: want } });
        device.lost.then((info) => post({ type: "error", message: `gpu device lost: ${info.message}` }));
        device.onuncapturederror = (ev) => post({ type: "error", message: `gpu error: ${ev.error.message}` });
        const module = device.createShaderModule({ code: WGSL });
        const info = await module.getCompilationInfo();
        const bad = info.messages.filter((x) => x.type === "error");
        if (bad.length) throw new Error(`wgsl: ${bad.map((x) => `${x.lineNum}: ${x.message}`).join("; ")}`);
        pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
        pool = device.createBuffer({ size: POOL_MAX * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        db = await Lcvt1Db.open(httpSource(m.dbBase), { maxBundles: 64 });
        post({ type: "ready", adapter: adapter.info?.description || adapter.info?.vendor || "", limits: `storage ${device.limits.maxStorageBufferBindingSize} wg ${device.limits.maxComputeInvocationsPerWorkgroup}` });
        void pump();
    } catch (error) {
        post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    }
}

self.onmessage = (ev: MessageEvent<AlignIn>) => {
    const m = ev.data;
    if (m.type === "init") void init(m);
    else {
        const { port } = m;
        port.onmessage = (e: MessageEvent<AlignRequest>) => {
            pending.push({ msg: e.data, port, res: new Float32Array(0) });
            void pump();
        };
    }
};
