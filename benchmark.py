#!/usr/bin/env python
"""Compare teacher vs student: parameters, model size, FLOPs, inference latency.

Works with checkpoints or, if none are given, with freshly built architectures
(latency/params do not depend on trained weights).

Example:
    python scripts/benchmark.py --teacher outputs/benchmark/teacher/best.pt \
        --student outputs/benchmark/student/best.pt
    python scripts/benchmark.py            # architecture-only comparison
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from aekdlight.models import build_model  # noqa: E402
from aekdlight.utils import count_parameters, get_device, load_model_from_checkpoint, save_json  # noqa: E402


def size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def gflops(model, img_size, device) -> float:
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2e9          # report GMACs-style (multiply-adds)


@torch.no_grad()
def latency_ms(model, img_size, device, batch=1, warmup=10, iters=50) -> float:
    x = torch.randn(batch, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def load(kind, ckpt, arch, img_size, device):
    if ckpt:
        m, ck = load_model_from_checkpoint(ckpt, device)
        return m, ck["arch"], ck["img_size"]
    kw = {"pretrained": False} if kind == "teacher" else {}
    return build_model(kind, arch, 4, **kw).to(device).eval(), arch, img_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--student", default=None)
    ap.add_argument("--teacher-arch", default="regnety_aekd")
    ap.add_argument("--student-arch", default="aekdlight")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()

    device = get_device(a.device)
    rows = {}
    for kind, ck, arch in (("teacher", a.teacher, a.teacher_arch), ("student", a.student, a.student_arch)):
        m, arch, size = load(kind, ck, arch, a.img_size, device)
        rows[kind] = {
            "arch": arch,
            "params_M": count_parameters(m) / 1e6,
            "size_MB": size_mb(m),
            "GFLOPs": gflops(m, size, device),
            f"latency_ms_bs{a.batch}_{device.type}": latency_ms(m, size, device, a.batch, iters=a.iters),
        }
    t, s = rows["teacher"], rows["student"]
    lat_key = [k for k in t if k.startswith("latency")][0]
    rows["comparison"] = {
        "param_reduction_%": 100 * (1 - s["params_M"] / t["params_M"]),
        "flop_reduction_%": 100 * (1 - s["GFLOPs"] / t["GFLOPs"]),
        "speedup_x": t[lat_key] / s[lat_key],
    }
    for k, v in rows.items():
        print(f"{k:>10}: " + ", ".join(f"{kk}={vv:.3f}" if isinstance(vv, float) else f"{kk}={vv}"
                                      for kk, vv in v.items()))
    if a.out:
        save_json(rows, a.out)


if __name__ == "__main__":
    main()
