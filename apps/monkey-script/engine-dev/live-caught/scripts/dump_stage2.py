"""Dump reference Stage-2 query features and alignments for the TS stage-2 check."""
import json
from pathlib import Path

import numpy as np

from live_caught.signals import align_multisignal_fft, extract_multisignal
from live_caught.vectordb import ExternalVectorDB

A = Path("C:/Users/ranolp/Projects/01-GitHub/RanolP/live-caught-assets")
G = Path(__file__).resolve().parent.parent / "golden"
cqt = np.load(G / "cqt.npy")
ref = json.loads((G / "ref_ort.json").read_text())
db = ExternalVectorDB.load(A / "live_caught_music_db_v0.6.0.lcvdb.npz")
out = {}
for step, c in [(0, 8), (5, 16), (10, 24)]:
    q = extract_multisignal(cqt[:, 50 * step : 50 * step + c * 25])
    ob = ref["per_ctx"][step][str(c)]
    qp = np.concatenate([q.bass_chroma, q.dlnco, q.onset_flux], axis=1).astype(np.float32)
    out[f"q_{step}_{c}"] = qp
    for u, aid, off, _ in ob["cands"][:3]:
        r = db.get_stage2_track(aid)
        al = align_multisignal_fft(q, r, off, 10.0)
        print(step, c, aid, len(r.bass_chroma), al.combined_score, al.peak_zscore, al.best_offset_s, al.best_semitone)
    r = db.get_stage2_track(ob["aid"])
    out[f"r_{ob['aid']}"] = np.concatenate([r.bass_chroma, r.dlnco, r.onset_flux], axis=1).astype(np.float32)
np.savez(G / "stage2_dump.npz", **out)
