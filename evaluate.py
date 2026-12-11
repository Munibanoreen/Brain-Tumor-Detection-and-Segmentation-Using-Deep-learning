#!/usr/bin/env python
"""Evaluate any saved checkpoint (teacher or student) on a test folder.

Example:
    python scripts/evaluate.py --checkpoint outputs/benchmark/student/best.pt \
        --test-dir data/benchmark/test --out outputs/benchmark/eval_student
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aekdlight.data import build_test_loader  # noqa: E402
from aekdlight.engine import final_test  # noqa: E402
from aekdlight.utils import get_device, load_model_from_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-crop-brain", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    device = get_device(a.device)
    model, ckpt = load_model_from_checkpoint(a.checkpoint, device)
    loader, classes = build_test_loader(a.test_dir, ckpt["img_size"], a.batch_size,
                                        not a.no_crop_brain, a.num_workers)
    if classes != ckpt["class_names"]:
        raise ValueError(f"Test classes {classes} != checkpoint classes {ckpt['class_names']}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    final_test(model, loader, device, classes, a.out, tta=not a.no_tta)


if __name__ == "__main__":
    main()
