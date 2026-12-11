"""Training / evaluation loops shared by teacher and student scripts."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .metrics import compute_metrics, format_report
from .utils import CSVLogger, save_checkpoint, save_json


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device, tta: bool = False, amp: bool = True, collect_embed: bool = False):
    """Return labels, softmax probabilities (and embeddings). TTA = mean of image + h-flip."""
    model.eval()
    ys, ps, es = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with _autocast(device, amp):
            out = model(x)
            prob = F.softmax(out["logits"].float(), 1)
            if tta:
                prob = 0.5 * (prob + F.softmax(model(torch.flip(x, dims=[3]))["logits"].float(), 1))
        ys.append(y.numpy())
        ps.append(prob.cpu().numpy())
        if collect_embed:
            es.append(out["embed"].float().cpu().numpy())
    res = {"labels": np.concatenate(ys), "probs": np.concatenate(ps)}
    if collect_embed:
        res["embeds"] = np.concatenate(es)
    return res


def train_one_epoch(model, loader, optimizer, step_fn: Callable, device, scaler, amp=True,
                    grad_clip: float | None = 5.0, params_to_clip=None):
    model.train()
    totals, n, correct = {}, 0, 0
    pbar = tqdm(loader, leave=False, desc="train")
    for x, y in pbar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            loss, parts, logits = step_fn(x, y)
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params_to_clip or model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        bs = y.size(0)
        n += bs
        correct += (logits.argmax(1) == y).sum().item()
        totals["loss"] = totals.get("loss", 0.0) + loss.item() * bs
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + float(v) * bs
        pbar.set_postfix(loss=f"{totals['loss']/n:.4f}", acc=f"{correct/n:.4f}")
    stats = {f"train_{k}": v / n for k, v in totals.items()}
    stats["train_acc"] = correct / n
    return stats


def fit(*, model, train_loader, val_loader, optimizer, scheduler, step_fn, device, epochs,
        out_dir, kind, arch, model_kwargs, class_names, img_size, amp=True, params_to_clip=None,
        early_stop_patience: int | None = None):
    """Generic loop: trains, validates each epoch, keeps best checkpoint by val macro-F1."""
    out_dir = Path(out_dir)
    logger = CSVLogger(out_dir / "history.csv")
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    best, best_epoch, bad = -1.0, 0, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, step_fn, device, scaler, amp,
                             params_to_clip=params_to_clip)
        pv = predict(model, val_loader, device, amp=amp)
        vm = compute_metrics(pv["labels"], pv["probs"], class_names)
        val_loss = float(F.nll_loss(torch.log(torch.from_numpy(pv["probs"]).clamp_min(1e-8)),
                                    torch.from_numpy(pv["labels"]).long()))
        scheduler.step(vm["macro_f1"])
        lr = max(g["lr"] for g in optimizer.param_groups)

        row = {"epoch": epoch, **tr, "val_loss": val_loss, "val_acc": vm["accuracy"],
               "val_macro_f1": vm["macro_f1"], "lr": lr, "time_s": time.time() - t0}
        logger.log(row)
        print(f"[{kind}] epoch {epoch:03d}/{epochs} | loss {tr['train_loss']:.4f} "
              f"acc {tr['train_acc']:.4f} | val_acc {vm['accuracy']:.4f} "
              f"val_f1 {vm['macro_f1']:.4f} | lr {lr:.2e} | {row['time_s']:.0f}s")

        ckpt_args = dict(kind=kind, arch=arch, model_kwargs=model_kwargs,
                         class_names=class_names, img_size=img_size)
        save_checkpoint(out_dir / "last.pt", model, **ckpt_args, extra={"epoch": epoch})
        if vm["macro_f1"] > best:
            best, best_epoch, bad = vm["macro_f1"], epoch, 0
            save_checkpoint(out_dir / "best.pt", model, **ckpt_args,
                            extra={"epoch": epoch, "val_metrics": vm})
        else:
            bad += 1
            if early_stop_patience and bad >= early_stop_patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break
    print(f"Best val macro-F1 {best:.4f} at epoch {best_epoch}")
    return best_epoch


def final_test(model, test_loader, device, class_names, out_dir, tta=True, amp=True, tag="test"):
    """Evaluate on the held-out test set, save metrics JSON + figures."""
    from . import visualize as viz

    out_dir = Path(out_dir)
    res = predict(model, test_loader, device, tta=tta, amp=amp, collect_embed=True)
    m = compute_metrics(res["labels"], res["probs"], class_names)
    print(format_report(m))
    save_json(m, out_dir / f"{tag}_metrics.json")
    np.savez_compressed(out_dir / f"{tag}_predictions.npz", **res)

    viz.plot_confusion(np.array(m["confusion_matrix"]), class_names, out_dir / f"{tag}_confusion.png")
    viz.plot_roc(res["labels"], res["probs"], class_names, out_dir / f"{tag}_roc.png")
    viz.plot_pr(res["labels"], res["probs"], class_names, out_dir / f"{tag}_pr.png")
    viz.plot_tsne(res["embeds"], res["labels"], class_names, out_dir / f"{tag}_tsne.png")
    if (out_dir / "history.csv").exists():
        viz.plot_history(out_dir / "history.csv", out_dir / "training_curves.png")
    return m
