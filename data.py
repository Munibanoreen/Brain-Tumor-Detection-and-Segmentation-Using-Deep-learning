"""Data loading and preprocessing.

Expected layout (PyTorch ImageFolder, one folder per class):

    <root>/train/glioma/*.jpg      <root>/test/glioma/*.jpg
    <root>/train/meningioma/...    <root>/test/meningioma/...
    <root>/train/notumor/...       <root>/test/notumor/...
    <root>/train/pituitary/...     <root>/test/pituitary/...

Use ``scripts/prepare_data.py`` to build this layout from the raw datasets.
A stratified validation split is carved out of *train* for model selection
and the LR scheduler; the test split is only used for the final evaluation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CropBrain:
    """Crop the image to the bounding box of the head (removes black background).

    A light-weight stand-in for the "skull stripping" box in the paper's
    Fig. 1: it removes empty background so the brain fills the frame.
    """

    def __init__(self, threshold: int = 20, margin: int = 4):
        self.threshold, self.margin = threshold, margin

    def __call__(self, img: Image.Image) -> Image.Image:
        g = np.asarray(img.convert("L"))
        ys, xs = np.where(g > self.threshold)
        if len(xs) < 100:
            return img
        m = self.margin
        x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, g.shape[1] - 1)
        y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, g.shape[0] - 1)
        return img.crop((x0, y0, x1 + 1, y1 + 1))


def build_transforms(img_size: int = 224, train: bool = True, crop_brain: bool = True):
    pre = [CropBrain()] if crop_brain else []
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        aug = [
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:  # Eq. (1): resize + centre-crop to 224x224
        aug = [transforms.Resize((img_size + 16, img_size + 16)), transforms.CenterCrop(img_size)]
    return transforms.Compose(pre + aug + norm)


def _targets(ds) -> np.ndarray:
    if isinstance(ds, Subset):
        return np.asarray(ds.dataset.targets)[ds.indices]
    return np.asarray(ds.targets)


def class_counts(ds, num_classes: int) -> np.ndarray:
    return np.bincount(_targets(ds), minlength=num_classes)


def class_weights(ds, num_classes: int) -> torch.Tensor:
    counts = class_counts(ds, num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def build_loaders(data_cfg: dict, batch_size: int, seed: int = 42):
    root = Path(data_cfg["root"])
    img_size = data_cfg.get("img_size", 224)
    crop = data_cfg.get("crop_brain", True)
    nw = data_cfg.get("num_workers", 4)

    train_full = datasets.ImageFolder(root / "train", build_transforms(img_size, True, crop))
    train_eval = datasets.ImageFolder(root / "train", build_transforms(img_size, False, crop))
    test_ds = datasets.ImageFolder(root / "test", build_transforms(img_size, False, crop))
    if train_full.classes != test_ds.classes:
        raise ValueError(f"train/test class folders differ: {train_full.classes} vs {test_ds.classes}")
    class_names = train_full.classes
    nc = len(class_names)

    idx = np.arange(len(train_full))
    val_frac = data_cfg.get("val_fraction", 0.1)
    if val_frac > 0:
        tr_idx, va_idx = train_test_split(idx, test_size=val_frac, random_state=seed,
                                          stratify=train_full.targets)
    else:
        tr_idx, va_idx = idx, idx[:0]
    train_ds = Subset(train_full, tr_idx.tolist())
    val_ds = Subset(train_eval, va_idx.tolist()) if len(va_idx) else Subset(test_ds, list(range(len(test_ds))))

    sampler = None
    if data_cfg.get("weighted_sampler", True):
        t = _targets(train_ds)
        w_cls = 1.0 / np.maximum(np.bincount(t, minlength=nc), 1)
        sampler = WeightedRandomSampler(torch.as_tensor(w_cls[t], dtype=torch.double),
                                        num_samples=len(t), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              shuffle=sampler is None, num_workers=nw, pin_memory=pin,
                              drop_last=len(train_ds) > batch_size, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin)

    cw = class_weights(train_ds, nc) if data_cfg.get("class_weighted_loss", False) else None
    info = {
        "class_names": class_names,
        "num_classes": nc,
        "class_weights": cw,
        "sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "train_counts": class_counts(train_ds, nc).tolist(),
        "test_counts": class_counts(test_ds, nc).tolist(),
    }
    return train_loader, val_loader, test_loader, info


def build_test_loader(test_dir: str, img_size: int = 224, batch_size: int = 32,
                      crop_brain: bool = True, num_workers: int = 4):
    ds = datasets.ImageFolder(test_dir, build_transforms(img_size, False, crop_brain))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers), ds.classes
