from __future__ import annotations

import copy
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _set_by_path(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """Load a YAML config; apply ``key.sub=value`` overrides (values parsed as YAML)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must look like key=value, got '{ov}'")
        k, v = ov.split("=", 1)
        _set_by_path(cfg, k.strip(), _parse_value(v))
    return cfg


def _parse_value(v: str):
    val = yaml.safe_load(v)
    if isinstance(val, str):        # YAML 1.1 reads "1e-3" as a string
        try:
            return float(val)
        except ValueError:
            pass
    return val


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for k, v in overrides.items():
        _set_by_path(cfg, k, v)
    return cfg


def save_checkpoint(path, model, kind: str, arch: str, model_kwargs: dict,
                    class_names: list[str], img_size: int, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": kind,
        "arch": arch,
        "model_kwargs": model_kwargs,
        "class_names": class_names,
        "img_size": img_size,
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, path)


def load_model_from_checkpoint(path, device="cpu"):
    from .models import build_model

    ckpt = torch.load(path, map_location=device, weights_only=False)
    kwargs = dict(ckpt["model_kwargs"])
    if ckpt["kind"] == "teacher":
        kwargs["pretrained"] = False          # weights come from the checkpoint
    model = build_model(ckpt["kind"], ckpt["arch"], len(ckpt["class_names"]), **kwargs)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class CSVLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._header = None

    def log(self, row: dict):
        new = self._header is None
        if new:
            self._header = list(row.keys())
        with open(self.path, "w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._header)
            if new:
                w.writeheader()
            w.writerow(row)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
