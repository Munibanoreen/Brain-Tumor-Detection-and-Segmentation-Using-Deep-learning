"""Evaluation metrics (paper Eqs. 20-24) + ROC / PR AUC."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import label_binarize


def specificity_per_class(cm: np.ndarray) -> np.ndarray:
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    return tn / np.maximum(tn + fp, 1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    nc = len(class_names)
    y_pred = probs.argmax(1)
    labels = list(range(nc))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    spec = specificity_per_class(cm)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_specificity": float(spec.mean()),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                   "specificity": float(spec[i]), "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
    }
    # AUCs need every class present in y_true
    if len(np.unique(y_true)) == nc:
        y_bin = label_binarize(y_true, classes=labels)
        try:
            out["macro_auc"] = float(roc_auc_score(y_bin, probs, average="macro"))
            out["micro_auc"] = float(roc_auc_score(y_bin.ravel(), probs.ravel()))
            out["macro_ap"] = float(average_precision_score(y_bin, probs, average="macro"))
            for i, name in enumerate(class_names):
                out["per_class"][name]["auc"] = float(roc_auc_score(y_bin[:, i], probs[:, i]))
        except ValueError:
            pass
    return out


def format_report(m: dict) -> str:
    lines = [f"{'class':<14}{'prec':>8}{'recall':>8}{'f1':>8}{'spec':>8}{'auc':>8}{'n':>6}"]
    for name, d in m["per_class"].items():
        lines.append(f"{name:<14}{d['precision']:>8.4f}{d['recall']:>8.4f}{d['f1']:>8.4f}"
                     f"{d['specificity']:>8.4f}{d.get('auc', float('nan')):>8.4f}{d['support']:>6d}")
    lines.append("-" * 60)
    lines.append(f"accuracy {m['accuracy']*100:.2f}% | macro-F1 {m['macro_f1']:.4f} | "
                 f"weighted-F1 {m['weighted_f1']:.4f} | macro-AUC {m.get('macro_auc', float('nan')):.4f}")
    return "\n".join(lines)
