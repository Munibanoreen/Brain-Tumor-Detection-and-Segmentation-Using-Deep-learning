#!/usr/bin/env python
"""Grad-CAM visualisation for teacher and/or student.

Picks N images per class from a test folder and writes a grid:
    original | teacher Grad-CAM | student Grad-CAM

Example:
    python scripts/gradcam.py --test-dir data/benchmark/test \
        --teacher outputs/benchmark/teacher/best.pt \
        --student outputs/benchmark/student/best.pt --per-class 2 \
        --out outputs/benchmark/gradcam.png
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from aekdlight.data import CropBrain, build_transforms  # noqa: E402
from aekdlight.gradcam import GradCAM, overlay  # noqa: E402
from aekdlight.utils import get_device, load_model_from_checkpoint  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--student", default=None)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--out", default="gradcam.png")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not (a.teacher or a.student):
        ap.error("give --teacher and/or --student")

    device = get_device(a.device)
    models = []
    for name, path in (("Teacher", a.teacher), ("Student", a.student)):
        if path:
            m, ck = load_model_from_checkpoint(path, device)
            models.append((name, m, GradCAM(m), ck))
    ck = models[0][3]
    classes, size = ck["class_names"], ck["img_size"]
    tf = build_transforms(size, train=False, crop_brain=True)
    show_tf = transforms.Compose([CropBrain(), transforms.Resize((size + 16, size + 16)),
                                  transforms.CenterCrop(size)])

    random.seed(a.seed)
    samples = []
    for ci, c in enumerate(classes):
        files = sorted(p for p in (Path(a.test_dir) / c).iterdir() if p.suffix.lower() in IMG_EXT)
        samples += [(p, ci) for p in random.sample(files, min(a.per_class, len(files)))]

    cols = 1 + len(models)
    fig, axes = plt.subplots(len(samples), cols, figsize=(3 * cols, 3 * len(samples)), squeeze=False)
    for r, (path, label) in enumerate(samples):
        img = Image.open(path).convert("RGB")
        shown = np.asarray(show_tf(img))
        x = tf(img).unsqueeze(0).to(device)
        axes[r, 0].imshow(shown)
        axes[r, 0].set_title(f"true: {classes[label]}", fontsize=9)
        for k, (name, _m, cam_fn, _) in enumerate(models, start=1):
            cam, pred, probs = cam_fn(x)
            axes[r, k].imshow(overlay(shown, cam))
            axes[r, k].set_title(f"{name}: {classes[pred]} ({probs[pred]:.2f})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=180)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
