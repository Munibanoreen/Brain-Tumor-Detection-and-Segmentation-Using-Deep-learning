#!/usr/bin/env python
"""Train the AE-KDLight student with multi-level knowledge distillation
from a frozen, pre-trained teacher (paper Eqs. 16-19).

Example:
    python scripts/train_student.py --config configs/benchmark.yaml
    # student without KD (plain cross-entropy):
    python scripts/train_student.py --config configs/benchmark.yaml --override kd.enabled=false
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from aekdlight.data import build_loaders  # noqa: E402
from aekdlight.engine import final_test, fit  # noqa: E402
from aekdlight.losses import DistillationLoss  # noqa: E402
from aekdlight.models import build_model  # noqa: E402
from aekdlight.utils import (count_parameters, get_device, load_config,  # noqa: E402
                             load_model_from_checkpoint, save_json, set_seed)


def main(cfg: dict, run_name: str = "student"):
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device"))
    scfg, tr, kd = cfg["student"], cfg["student"]["train"], cfg["kd"]
    out_dir = Path(cfg["output_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config.json")

    train_loader, val_loader, test_loader, info = build_loaders(cfg["data"], tr["batch_size"], cfg.get("seed", 42))
    nc = info["num_classes"]
    print(f"Classes: {info['class_names']} | sizes: {info['sizes']}")

    student = build_model("student", scfg["arch"], nc, **scfg["model"]).to(device)
    print(f"Student params: {count_parameters(student)/1e6:.3f}M")

    teacher = None
    if kd.get("enabled", True):
        teacher, tck = load_model_from_checkpoint(kd["teacher_ckpt"], device)
        if tck["class_names"] != info["class_names"]:
            raise ValueError(f"Teacher classes {tck['class_names']} != data classes {info['class_names']}")
        teacher.eval()
        for p in teacher.parameters():           # teacher is frozen
            p.requires_grad_(False)
        print(f"Loaded frozen teacher '{tck['arch']}' ({count_parameters(teacher)/1e6:.2f}M params)")

    cw = info["class_weights"].to(device) if info["class_weights"] is not None else None
    criterion = DistillationLoss(
        student_embed_dim=student.embed_dim,
        teacher_embed_dim=teacher.embed_dim if teacher else 1,
        student_spatial_dim=student.spatial_dim,
        teacher_spatial_dim=teacher.spatial_dim if teacher else None,
        temperature=kd["temperature"], alpha_ce=kd["alpha_ce"], alpha_kd=kd["alpha_kd"],
        alpha_feat=kd["alpha_feat"], feat_mode=kd["feat_mode"],
        label_smoothing=tr.get("label_smoothing", 0.0), class_weights=cw,
        use_kd=teacher is not None,
    ).to(device)

    trainable = list(student.parameters()) + list(criterion.parameters())  # incl. feature projectors
    optimizer = torch.optim.AdamW(trainable, lr=tr["lr"], weight_decay=tr["weight_decay"])
    sc = cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=sc["factor"], patience=sc["patience"], min_lr=sc["min_lr"])

    def step_fn(x, y):
        criterion.train()
        s_out = student(x)
        t_out = None
        if teacher is not None:
            with torch.no_grad():
                t_out = teacher(x)
        loss, parts = criterion(s_out, y, t_out)
        return loss, parts, s_out["logits"]

    fit(model=student, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer,
        scheduler=scheduler, step_fn=step_fn, device=device, epochs=tr["epochs"], out_dir=out_dir,
        kind="student", arch=scfg["arch"], model_kwargs=scfg["model"],
        class_names=info["class_names"], img_size=cfg["data"]["img_size"], amp=cfg.get("amp", True),
        params_to_clip=trainable, early_stop_patience=tr.get("early_stop_patience"))

    best, _ = load_model_from_checkpoint(out_dir / "best.pt", device)
    return final_test(best, test_loader, device, info["class_names"], out_dir,
                      tta=cfg.get("tta", True), amp=cfg.get("amp", True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key.sub=value pairs")
    ap.add_argument("--run-name", default="student", help="sub-folder of output_dir")
    a = ap.parse_args()
    main(load_config(a.config, a.override), a.run_name)
