"""Exports encoder + singing head as ONE INT8 ONNX: cqt [N,1,144,200] (already CMVN-normalised) -> embedding [N,128], singing [N].

  uv run python scripts/export_onnx.py ASSETS_DIR model/ [--weight-type QInt8|QUInt8]
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

from live_caught.models import CQTResNetPrecision
from live_caught.singing import build_head


class Combined(torch.nn.Module):
    def __init__(self, enc, head):
        super().__init__()
        self.enc, self.head = enc, head

    def forward(self, x):
        e = self.enc
        h = e.time_pool(e.freq_pool(e.stages(e.stem(x))))
        emb = F.normalize(e.head(h), p=2, dim=-1)
        return emb, torch.sigmoid(self.head(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("assets", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weight-type", default="QUInt8")
    ap.add_argument("--quantize", default="all", help="'all' or comma op list e.g. Conv")
    a = ap.parse_args()
    sd = torch.load(a.assets / "cqt_resnet_p_db_only_8s_v0.6.0.pt", map_location="cpu", weights_only=True)
    enc = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).eval()
    enc.load_state_dict(sd)
    ck = torch.load(a.assets / "singing_head_v0.6.0.pt", map_location="cpu", weights_only=False)
    head = build_head(ck["kind"], ck["in_dim"], ck.get("hidden", 64))
    head.load_state_dict(ck["state_dict"])
    head.eval()
    model = Combined(enc, head).eval()
    x = torch.randn(2, 1, 144, 200)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / "live_caught_v0.6.0_int8_singing.onnx"
    with tempfile.TemporaryDirectory() as td:
        fp32 = Path(td) / "fp32.onnx"
        torch.onnx.export(model, x, fp32, input_names=["cqt"], output_names=["embedding", "singing"],
                          dynamic_axes={"cqt": {0: "n"}, "embedding": {0: "n"}, "singing": {0: "n"}},
                          opset_version=18, dynamo=False)
        kw = {} if a.quantize == "all" else {"op_types_to_quantize": a.quantize.split(",")}
        quantize_dynamic(fp32, out, weight_type=getattr(QuantType, a.weight_type), **kw)
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    cos, dp = [], []
    for _ in range(32):
        xi = torch.randn(4, 1, 144, 200)
        with torch.no_grad():
            re, rp = model(xi)
        ge, gp = sess.run(None, {"cqt": xi.numpy()})
        cos += list((re.numpy() * ge).sum(1))
        dp += list(np.abs(rp.numpy() - gp))
    print(f"{out} {out.stat().st_size/1e6:.2f} MB | cos mean {np.mean(cos):.5f} min {np.min(cos):.5f} | singing max|dp| {np.max(dp):.4f}")
    x1 = np.random.randn(1, 1, 144, 200).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"cqt": x1})
    t = time.perf_counter()
    for _ in range(100):
        sess.run(None, {"cqt": x1})
    print(f"{(time.perf_counter()-t)/100*1000:.2f} ms/shingle python ORT 1 thread")


if __name__ == "__main__":
    main()
