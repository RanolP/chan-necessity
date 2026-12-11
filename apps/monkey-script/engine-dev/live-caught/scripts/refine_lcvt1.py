"""v0.7.0 reference: offline boundary refinement (live_caught.refine) of the v0.6.0 timeline in golden/ref_lcvt1.json.

  uv run python scripts/refine_lcvt1.py --db DBDIR --golden golden
Adds `segments_refined` and `ranges_refined` to ref_lcvt1.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from live_caught.httpdb import HttpVectorDB
from live_caught.range_eval import final_timeline
from live_caught.refine import refine_timeline
from live_caught.signals import extract_multisignal
from reference_lcvt1 import Lcvt1Tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    a = ap.parse_args()
    G = a.golden
    ref = json.loads((G / "ref_lcvt1.json").read_text(encoding="utf-8"))
    cqt = np.load(G / "cqt.npy")
    dur = ref["dur"]
    tr = Lcvt1Tracks(HttpVectorDB(a.db))
    tl = {"steps": [{"t": s["t"], "p": float(q)} for s, q in zip(ref["steps"], ref["sung"])],
          "segments": [{"start_s": round(s["start_s"], 1), "end_s": round(s["end_s"], 1), "song_id": s["song_id"]} for s in ref["segments"]]}
    rs, segs = refine_timeline(tl, dur, extract_multisignal(cqt), cqt, tr, tr.uuid_to_aids)
    ref["segments_refined"] = segs
    ref["ranges_refined"] = [{"start_s": round(x.start, 1), "end_s": round(x.end, 1), "label": x.label} for x in rs]
    (G / "ref_lcvt1.json").write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    print("v0.6.0 ranges / v0.7.0 refined ranges")
    for name, rr in (("0.6.0", ref["ranges"]), ("0.7.0", ref["ranges_refined"])):
        print(name)
        for r in rr:
            print("  ", r["start_s"], r["end_s"], r["label"][:8])
    print("segments before:", [(round(s["start_s"],1), round(s["end_s"],1)) for s in ref["segments"]])
    print("segments after: ", [(s["start_s"], s["end_s"]) for s in segs])


if __name__ == "__main__":
    main()
