"""Python reference run of the v0.6.0 pipeline on a PCM slice, writing golden outputs for the TS parity check.

  uv run python scripts/reference.py --pcm golden/slice_2400_1500.f32 --assets ASSETS --onnx model/live_caught_v0.6.0_int8_singing.onnx --out golden

Encoder modes (both written): `ort` = INT8 ONNX on CPU (the parity target), `bf16` = CUDA bf16 .pt (the v0.6.0 release path).
Stage-1..3 + finalize are the repo's own code (GPU stage-1/stage-2 as in scripts/build_demo_timelines_fast.py).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import live_caught.tracking as tracking
from live_caught.catalog import SongCatalog
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.gpu_align import CachedDB, GpuAligner, plan_step_jobs
from live_caught.gpu_stage1 import Stage1Cache
from live_caught.models import CQTResNetPrecision
from live_caught.range_eval import final_timeline
from live_caught.signals import extract_multisignal
from live_caught.singing import encode_with_singing, smooth_singing
from live_caught.tracking import Stage3StreamTracker, StreamTrackerConfig, finalize_stream_segments
from live_caught.vectordb import ExternalVectorDB

FPS, HOP_S, HOP_F, SHINGLE_F = 25.0, 2.0, 50, 200
CTX = {8: 1, 16: 5, 24: 9}
V060 = {"min_locked_hits": 6, "hold_peak_z": 1.8, "hold_score": 0.85, "strong_lock_score": 1.25,
        "confirm_lock_score": 1.15, "max_miss_streak": 8}


def shingles(cqt: np.ndarray) -> np.ndarray:
    n = (cqt.shape[1] - SHINGLE_F) // HOP_F + 1
    return np.stack([cqt[:, k * HOP_F : k * HOP_F + SHINGLE_F] for k in range(n)])


def encode_ort(sess, cqt):
    sh = shingles(cqt).astype(np.float32)
    m = sh.mean(axis=(1, 2), keepdims=True)
    sd = sh.std(axis=(1, 2), keepdims=True) + np.float32(1e-4)
    x = ((sh - m) / sd)[:, None].astype(np.float32)
    es, ps = [], []
    for a in range(0, len(x), 64):
        e, p = sess.run(None, {"cqt": x[a : a + 64]})
        es.append(e)
        ps.append(p)
    return np.concatenate(es), np.concatenate(ps)


def encode_bf16(model, cqt, head):
    sh = shingles(cqt)
    es, ps = [], []
    for a in range(0, len(sh), 256):
        e, p = encode_with_singing(model, sh[a : a + 256], path=head)
        es.append(e)
        ps.append(p)
    return np.concatenate(es), np.concatenate(ps)


def run_pipeline(emb, p_sing, s1, db, uuid_to_aids, cat, cqt, cfg, dur):
    aligner = GpuAligner()
    tracking.align_multisignal_fft = aligner.align
    trackers = {c: Stage3StreamTracker(db, uuid_to_aids, cat, cfg) for c in CTX}
    chosen, steps, per_ctx = [], [], []
    for i in range(len(emb)):
        t_start, f0 = i * HOP_S, i * HOP_F
        work, res = {}, {}
        for c, m in CTX.items():
            cands = s1.candidates(i, m, top_k=6)
            q_sig = extract_multisignal(cqt[:, f0 : f0 + int(c * FPS)])
            jobs = plan_step_jobs(trackers[c], q_sig, cands, db, uuid_to_aids, cfg, t_start)
            aligner.prefetch(q_sig, jobs)
            work[c] = (q_sig, cands)
        for c in CTX:
            q_sig, cands = work[c]
            obs = trackers[c].step(t_start, t_start + c, q_sig, cands)
            res[c] = (obs, cands, trackers[c].active_song is not None and obs.tracked)
        aligner.clear()
        pick = next((c for c in (8, 16, 24) if res[c][2]), None)
        c_use = pick or 24
        chosen.append(res[c_use][0])
        steps.append({"t": t_start, "c": c_use, "locked": bool(res[c_use][2])})
        per_ctx.append({str(c): {"sid": o.song_id, "aid": o.aid, "score": o.score, "peak_z": o.peak_z, "s1": o.s1,
                                 "offset_s": o.offset_s, "semitone": o.semitone, "tracked": bool(o.tracked),
                                 "locked": bool(lk), "cands": [(u, a, off, float(s)) for u, a, off, s in cd]}
                        for c, (o, cd, lk) in res.items()})
    segs = finalize_stream_segments(chosen, db, uuid_to_aids, cat, full_cqt=cqt, fps=FPS, ctx_s=16.0, config=cfg)
    sung = smooth_singing(p_sing, 1.0, 10.0)
    tl = {"steps": [{"t": s["t"], "p": float(q)} for s, q in zip(steps, sung)],
          "segments": [{"start_s": round(s.start_s, 1), "end_s": round(s.end_s, 1), "song_id": s.song_id,
                        "confidence": round(float(s.score_mean), 3)} for s in segs]}
    ranges = [{"start_s": round(x.start, 1), "end_s": round(x.end, 1), "label": x.label} for x in final_timeline(tl, dur)]
    return {
        "steps": steps, "per_ctx": per_ctx, "sung": [bool(x) for x in sung],
        "segments": [{"start_s": s.start_s, "end_s": s.end_s, "song_id": s.song_id, "title": s.title,
                      "semitone": s.semitone, "hits": s.hits, "take": s.take, "score_mean": float(s.score_mean)} for s in segs],
        "ranges": ranges,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcm", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-bf16", action="store_true")
    a = ap.parse_args()
    A = a.assets
    aud = np.fromfile(a.pcm, dtype=np.float32)
    dur = len(aud) / 16000
    cat = SongCatalog.load(A / "catalog_works_v0.6.0.jsonl")
    db0 = ExternalVectorDB.load(A / "live_caught_music_db_v0.6.0.lcvdb.npz")
    db = CachedDB(db0)
    idx = db0.to_shingle_index(cat)
    E = idx.embeddings
    uuid_to_aids: dict[str, list[int]] = {}
    for s, ar in set(zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist())):
        uuid_to_aids.setdefault(idx.idx_to_canonical_id[s], []).append(ar)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(E), 2000, replace=False)
    sub = torch.from_numpy(E[pick]).cuda()
    Eg = torch.from_numpy(E).cuda()
    hub = np.concatenate([torch.topk(Eg[i : i + 16384] @ sub.T, k=20, dim=1).values.mean(dim=1).cpu().numpy()
                          for i in range(0, len(E), 16384)]).astype(np.float32)
    del Eg, sub
    a.out.mkdir(parents=True, exist_ok=True)
    hub.tofile(a.onnx.parent / "live_caught_v0.6.0_hub.f32")
    np.save(a.out / "hub_pick.npy", pick.astype(np.int32))
    print("rows", len(E), "hub", hub.shape, float(hub.min()), float(hub.max()), flush=True)

    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    cqt = fe.log_cqt(aud, cmvn=False)
    np.save(a.out / "cqt.npy", cqt)
    cfg = replace(StreamTrackerConfig(), **V060)
    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(a.onnx), so, providers=["CPUExecutionProvider"])
    t = time.perf_counter()
    emb_o, p_o = encode_ort(sess, cqt)
    print(f"ort encode {len(emb_o)} shingles {time.perf_counter()-t:.1f}s", flush=True)
    np.savez(a.out / "enc_ort.npz", emb=emb_o, p=p_o)
    modes = [("ort", emb_o, p_o)]
    if not a.skip_bf16:
        sd = torch.load(A / "cqt_resnet_p_db_only_8s_v0.6.0.pt", map_location="cuda", weights_only=True)
        model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).cuda().eval()
        model.load_state_dict(sd)
        emb_b, p_b = encode_bf16(model, cqt, A / "singing_head_v0.6.0.pt")
        np.savez(a.out / "enc_bf16.npz", emb=emb_b, p=p_b)
        print("cos(bf16, ort) min", float((emb_b * emb_o).sum(1).min()), "singing max|dp|", float(np.abs(p_b - p_o).max()), flush=True)
        modes.append(("bf16", emb_b, p_b))
    for name, emb, p in modes:
        t = time.perf_counter()
        out = run_pipeline(emb, p, Stage1Cache(idx, hub, emb), db, uuid_to_aids, cat, cqt, cfg, dur)
        out["dur"] = dur
        (a.out / f"ref_{name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(name, f"{time.perf_counter()-t:.0f}s", len(out["segments"]), "segments", flush=True)
        for s in out["segments"]:
            print("  ", round(s["start_s"], 1), round(s["end_s"], 1), s["song_id"][:8], s["title"], s["semitone"])


if __name__ == "__main__":
    main()
