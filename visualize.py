"""Figures: confusion matrix, ROC, precision-recall, t-SNE, training curves."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import auc, precision_recall_curve, roc_curve  # noqa: E402
from sklearn.preprocessing import label_binarize  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, class_names, path, normalize: bool = False):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    data = cm / cm.sum(1, keepdims=True).clip(min=1) if normalize else cm
    im = ax.imshow(data, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    thr = data.max() / 2
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            txt = f"{data[i, j]:.2f}" if normalize else str(int(data[i, j]))
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if data[i, j] > thr else "black", fontsize=9)
    ax.set_title("Confusion matrix")
    _save(fig, path)


def plot_roc(y_true, probs, class_names, path):
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={auc(fpr, tpr):.4f})")
    fpr, tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
    ax.plot(fpr, tpr, "k--", lw=1.2, label=f"micro-avg (AUC={auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, path)


def plot_pr(y_true, probs, class_names, path):
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ax.plot(r, p, lw=1.6, label=f"{name} (AP={auc(r, p):.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def plot_tsne(embeds, labels, class_names, path, max_points: int = 3000, seed: int = 0):
    if len(embeds) < 10:
        return
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(embeds), size=min(max_points, len(embeds)), replace=False)
    perp = max(5, min(30, len(idx) // 4))
    z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=seed).fit_transform(embeds[idx])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    for i, name in enumerate(class_names):
        m = labels[idx] == i
        ax.scatter(z[m, 0], z[m, 1], s=6, alpha=0.7, label=name)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("t-SNE of learned embeddings")
    ax.legend(markerscale=3, fontsize=8)
    _save(fig, path)


def plot_history(csv_path, path):
    h = pd.read_csv(csv_path)
    loss_cols = [c for c in ("train_loss", "train_ce", "train_kd", "train_feat", "val_loss") if c in h]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for c in loss_cols:
        axes[0].plot(h["epoch"], h[c], label=c)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    for c in ("train_acc", "val_acc", "val_macro_f1"):
        if c in h:
            axes[1].plot(h["epoch"], h[c], label=c)
    axes[1].set_title("Accuracy / macro-F1")
    axes[1].set_xlabel("epoch")
    axes[1].legend(fontsize=8)
    _save(fig, path)
