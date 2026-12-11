#!/usr/bin/env python
"""Ablation study (paper Table 10).

Runs the student five times, adding one component at a time:

  1. baseline     Simple CNN, cross-entropy only
  2. +kd          Simple CNN + logit KD from the teacher
  3. +cbam        KD + CBAM
  4. +rope        KD + CBAM + RoPE attention
  5. full         KD + CBAM + RoPE + feature alignment  (= AE-KDLight)

The paper's ablation distils from a MobileNet teacher; pass that checkpoint
with --teacher-ckpt (train it with
``train_teacher.py --override teacher.arch=mobilenet_v2 output_dir=...``),
or leave the default to use the config's teacher.

Example:
    python scripts/ablation.py --config configs/benchmark.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aekdlight.utils import apply_overrides, load_config  # noqa: E402
from train_student import main as train_student  # noqa: E402

VARIANTS = [
    ("baseline", "None (Simple CNN, CE only)",
     {"kd.enabled": False, "student.model.use_cbam": False, "student.model.use_rope": False}),
    ("plus_kd", "Simple CNN + KD",
     {"kd.enabled": True, "kd.alpha_feat": 0.0, "kd.feat_mode": "none",
      "student.model.use_cbam": False, "student.model.use_rope": False}),
    ("plus_cbam", "KD + CBAM",
     {"kd.enabled": True, "kd.alpha_feat": 0.0, "kd.feat_mode": "none",
      "student.model.use_cbam": True, "student.model.use_rope": False}),
    ("plus_rope", "KD + CBAM + RoPE",
     {"kd.enabled": True, "kd.alpha_feat": 0.0, "kd.feat_mode": "none",
      "student.model.use_cbam": True, "student.model.use_rope": True}),
    ("full", "KD + CBAM + RoPE + Feature Alignment", {"kd.enabled": True,
                                                      "student.model.use_cbam": True,
                                                      "student.model.use_rope": True}),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of variant names to run")
    ap.add_argument("--override", nargs="*", default=[])
    a = ap.parse_args()

    base = load_config(a.config, a.override)
    if a.teacher_ckpt:
        base["kd"]["teacher_ckpt"] = a.teacher_ckpt
    out_csv = Path(base["output_dir"]) / "ablation" / "ablation_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, desc, ov in VARIANTS:
        if a.only and name not in a.only:
            continue
        print(f"\n===== Ablation: {name} ({desc}) =====")
        cfg = apply_overrides(base, ov)
        m = train_student(cfg, run_name=f"ablation/{name}")
        rows.append({"configuration": name, "components": desc,
                     "accuracy_%": round(100 * m["accuracy"], 2),
                     "macro_f1": round(m["macro_f1"], 4)})
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\n" + "\n".join(f"{r['configuration']:<10} {r['components']:<40} {r['accuracy_%']:>6}%"
                           for r in rows))
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
