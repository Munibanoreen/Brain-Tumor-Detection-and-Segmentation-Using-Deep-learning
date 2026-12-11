#!/usr/bin/env python
"""Train the teacher network (RegNetY-8GF + SE + RoPE + ECA by default).

Example:
    python scripts/train_teacher.py --config configs/benchmark.yaml
    python scripts/train_teacher.py --config configs/benchmark.yaml \
        --override teacher.arch=mobilenet_v2 output_dir=outputs/benchmark_mbv2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from aekdlight.data import build_loaders  # noqa: E402
from aekdlight.engine import final_test, fit  # noqa: E402
from aekdlight.models import build_model  # noqa: E402
from aekdlight.utils import (count_parameters, get_device, load_config,  # noqa: E402
                             load_model_from_checkpoint, save_json, set_seed)


def main(cfg: dict):
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device"))
    tcfg, tr = cfg["teacher"], cfg["teacher"]["train"]
    out_dir = Path(cfg["output_dir"]) / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config.json")

    train_loader, val_loader, test_loader, info = build_loaders(cfg["data"], tr["batch_size"], cfg.get("seed", 42))
    print(f"Classes: {info['class_names']} | sizes: {info['sizes']} | train counts: {info['train_counts']}")

    model = build_model("teacher", tcfg["arch"], info["num_classes"], **tcfg["model"]).to(device)
    print(f"Teacher '{tcfg['arch']}' params: {count_parameters(model)/1e6:.2f}M | device: {device}")

    params = [
        {"params": list(model.backbone_parameters()), "lr": tr["lr"] * tr.get("backbone_lr_mult", 1.0)},
        {"params": list(model.head_parameters()), "lr": tr["lr"]},
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=tr["weight_decay"])
    sc = cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=sc["factor"], patience=sc["patience"], min_lr=sc["min_lr"])

    cw = info["class_weights"].to(device) if info["class_weights"] is not None else None
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=tr.get("label_smoothing", 0.0))

    def step_fn(x, y):
        out = model(x)
        loss = criterion(out["logits"], y)
        return loss, {"ce": loss.detach()}, out["logits"]

    fit(model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer,
        scheduler=scheduler, step_fn=step_fn, device=device, epochs=tr["epochs"], out_dir=out_dir,
        kind="teacher", arch=tcfg["arch"], model_kwargs=tcfg["model"],
        class_names=info["class_names"], img_size=cfg["data"]["img_size"], amp=cfg.get("amp", True),
        early_stop_patience=tr.get("early_stop_patience"))

    best, _ = load_model_from_checkpoint(out_dir / "best.pt", device)
    return final_test(best, test_loader, device, info["class_names"], out_dir,
                      tta=cfg.get("tta", True), amp=cfg.get("amp", True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key.sub=value pairs")
    a = ap.parse_args()
    main(load_config(a.config, a.override))
