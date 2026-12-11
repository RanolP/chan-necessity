"""Reference run of the v0.6.0 pipeline over the lcvt1 static DB, with the release singing_uint8.onnx on ORT CPU (batch 1).

  uv run --project engine-dev/live-caught python scripts/reference_lcvt1.py --db DBDIR --onnx model/release_singing_uint8.onnx --golden golden
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

from live_caught.gpu_align import CachedDB
from live_caught.httpdb import HttpVectorDB
from live_caught.tracking import StreamTrackerConfig
import reference as R

STRIDE = 256
TOP_K = 8


class Lcvt1Stage1:
    def __init__(self, db: HttpVectorDB, uuid_of: dict[int, str], emb: np.ndarray):
        self.db, self.uuid_of, self.emb = db, uuid_of, emb
        self.n = len(emb)

    def candidates(self, i: int, M: int, top_k: int = TOP_K):
        j = min(self.n, i + M)
        q = self.emb[i:j]
        cs = self.db.search_stage1(q, np.arange(len(q), dtype=np.float32) * R.HOP_S, nprobe=2, top_k=TOP_K)
        return [(self.uuid_of[c.song_idx], c.song_idx * STRIDE + c.arr_local, float(c.coarse_offset_s), float(c.raw_score)) for c in cs]


class Lcvt1Tracks:
    def __init__(self, db: HttpVectorDB):
        self.tracks, self.uuid_to_aids, self.works, self.uuid_of = {}, {}, {}, {}
        for s in range(db._n_songs):
            b = db.fetch_song(s)
            u = b.work.id
            self.uuid_of[s] = u
            self.works[u] = b.work
            self.uuid_to_aids[u] = [s * STRIDE + a for a in sorted(b.arrangements)]
            for a, t in b.arrangements.items():
                self.tracks[s * STRIDE + a] = t

    def get_stage2_track(self, aid: int):
        return self.tracks.get(aid)


class Cat:
    def __init__(self, works):
        self.works = works

    def get(self, sid):
        return self.works.get(sid)

    def title_of(self, sid):
        w = self.works.get(sid)
        return w.display_title if w else sid[:8]

    def artist_of(self, sid):
        return None


def encode_b1(sess, cqt):
    sh = R.shingles(cqt).astype(np.float32)
    m = sh.mean(axis=(1, 2), keepdims=True)
    sd = sh.std(axis=(1, 2), keepdims=True) + np.float32(1e-4)
    x = ((sh - m) / sd)[:, None].astype(np.float32)
    es, ps = [], []
    for k in range(len(x)):
        e, p = sess.run(None, {"cqt": x[k : k + 1]})
        es.append(e[0])
        ps.append(float(np.asarray(p).reshape(-1)[0]))
    return np.stack(es), np.asarray(ps, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    a = ap.parse_args()
    G = a.golden
    cqt = np.load(G / "cqt.npy")
    dur = len(np.fromfile(G / "slice_2400_1500.f32", dtype=np.float32)) / 16000
    sess = ort.InferenceSession(str(a.onnx), ort.SessionOptions(), providers=["CPUExecutionProvider"])
    t = time.perf_counter()
    emb, p = encode_b1(sess, cqt)
    print(f"encode {len(emb)} shingles {time.perf_counter()-t:.1f}s", flush=True)
    np.savez(G / "enc_ort_release.npz", emb=emb, p=p)
    db = HttpVectorDB(a.db)
    tr = Lcvt1Tracks(db)
    cat = Cat(tr.works)
    cfg = replace(StreamTrackerConfig(), **R.V060)
    s1 = Lcvt1Stage1(db, tr.uuid_of, emb)
    t = time.perf_counter()
    out = R.run_pipeline(emb, p, s1, CachedDB(tr), tr.uuid_to_aids, cat, cqt, cfg, dur)
    out["dur"] = dur
    (G / "ref_lcvt1.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"pipeline {time.perf_counter()-t:.0f}s", len(out["segments"]), "segments", flush=True)
    for s in out["segments"]:
        print("  ", round(s["start_s"], 1), round(s["end_s"], 1), s["song_id"][:8], s["title"], s["semitone"])


if __name__ == "__main__":
    main()
