#!/usr/bin/env python
"""Build the train/test ImageFolder layout used by AE-KDLight.

Class folder names are normalised to: glioma, meningioma, notumor, pituitary.

1) Benchmark dataset (Kaggle "Brain Tumor MRI Dataset", masoudnickparvar)
   The paper uses 1,400 images per class (5,600 total) split 70/30 stratified.
   Point --src at one or more folders that contain the class sub-folders
   (e.g. the Kaggle "Training" and "Testing" folders); they are pooled,
   sampled to --per-class images, and re-split:

     python scripts/prepare_data.py benchmark \
         --src raw/brain-tumor-mri-dataset/Training raw/brain-tumor-mri-dataset/Testing \
         --dst data/benchmark --per-class 1400 --train-ratio 0.7

2) Epic & CSCR Hospital dataset (Mendeley zwr4ntf94j/4) ships with its own
   train/test partition, which the paper keeps. Point --train-src / --test-src
   at those folders:

     python scripts/prepare_data.py presplit \
         --train-src raw/epic_cscr/Train --test-src raw/epic_cscr/Test --dst data/epic_cscr

Add --link to create symlinks instead of copying files.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def canonical(name: str) -> str | None:
    n = name.lower().replace("-", "_").replace(" ", "_")
    if "glioma" in n:
        return "glioma"
    if "mening" in n:
        return "meningioma"
    if "pituit" in n:
        return "pituitary"
    if n.startswith("no") or "normal" in n or "healthy" in n:
        return "notumor"
    return None


def collect(dirs) -> dict[str, list[Path]]:
    found = defaultdict(list)
    for d in dirs:
        for sub in sorted(Path(d).iterdir()):
            if not sub.is_dir():
                continue
            c = canonical(sub.name)
            if c is None:
                print(f"  skipping unrecognised folder: {sub}")
                continue
            found[c] += sorted(p for p in sub.rglob("*") if p.suffix.lower() in IMG_EXT)
    return found


def place(files, dst_dir: Path, link: bool, prefix: str = ""):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in files:
        target = dst_dir / f"{prefix}{p.parent.parent.name}_{p.name}"
        if target.exists():
            continue
        if link:
            os.symlink(p.resolve(), target)
        else:
            shutil.copy2(p, target)


def report(dst: Path):
    print(f"\n{'class':<12}{'train':>8}{'test':>8}")
    for c in sorted(os.listdir(dst / "train")):
        n_tr = len(os.listdir(dst / "train" / c))
        n_te = len(os.listdir(dst / "test" / c)) if (dst / "test" / c).exists() else 0
        print(f"{c:<12}{n_tr:>8}{n_te:>8}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--src", nargs="+", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument("--per-class", type=int, default=1400, help="0 = use all images")
    b.add_argument("--train-ratio", type=float, default=0.7)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--link", action="store_true")
    p = sub.add_parser("presplit")
    p.add_argument("--train-src", required=True)
    p.add_argument("--test-src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--link", action="store_true")
    a = ap.parse_args()
    dst = Path(a.dst)

    if a.mode == "benchmark":
        rng = random.Random(a.seed)
        for c, files in sorted(collect(a.src).items()):
            rng.shuffle(files)
            if a.per_class:
                if len(files) < a.per_class:
                    print(f"  warning: {c} has only {len(files)} images (< {a.per_class})")
                files = files[: a.per_class]
            k = round(len(files) * a.train_ratio)
            place(files[:k], dst / "train" / c, a.link)
            place(files[k:], dst / "test" / c, a.link)
    else:
        for split, src in (("train", a.train_src), ("test", a.test_src)):
            for c, files in sorted(collect([src]).items()):
                place(files, dst / split / c, a.link)
    report(dst)


if __name__ == "__main__":
    main()
