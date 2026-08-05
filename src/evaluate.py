"""Evaluate a checkpoint on a held-out split.

    python -m src.evaluate --split test

Writes artifacts/metrics.json, artifacts/confusion_matrix.png, artifacts/roc_curve.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt  
import numpy as np  
import torch  
from sklearn.metrics import (  
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from src.config import Config  
from src.data import build_loader  
from src.model import load_checkpoint  


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def plot_confusion(cm: np.ndarray, class_names: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > vmax / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, auc: float, out_path: Path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", linewidth=1, color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(cfg: Config, ckpt_path: Path, split: str = "test") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.to(device)

    loader, class_names = build_loader(cfg, split)
    if ckpt.get("class_names") and ckpt["class_names"] != class_names:
        raise RuntimeError(
            f"Checkpoint classes {ckpt['class_names']} != dataset classes {class_names}. "
            "Labels would be inverted; refusing to report bogus metrics."
        )

    probs, y_true = collect_predictions(model, loader, device)
    y_pred = probs.argmax(axis=1)
    pos = 1 

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )
    auc = float(roc_auc_score(y_true, probs[:, pos])) if len(np.unique(y_true)) > 1 else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    report = {
        "split": split,
        "n_samples": int(len(y_true)),
        "class_names": class_names,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": auc,
        "per_class": {
            name: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])}
            for i, name in enumerate(class_names)
        },
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": cm.tolist(),
    }

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (cfg.artifacts_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_confusion(cm, class_names, cfg.artifacts_dir / "confusion_matrix.png")
    if not np.isnan(auc):
        plot_roc(y_true, probs[:, pos], auc, cfg.artifacts_dir / "roc_curve.png")

    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    print(f"Accuracy {report['accuracy']:.4f} | Macro-F1 {report['macro_f1']:.4f} | AUC {auc:.4f}")
    print(f"Wrote {cfg.artifacts_dir}/metrics.json (+ plots)")
    return report


def main(argv=None):
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=str, default=str(cfg.ckpt_path))
    ap.add_argument("--data-root", type=str, default=str(cfg.data_root))
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--max-per-class", type=int, default=cfg.max_per_class)
    a = ap.parse_args(argv)

    cfg.data_root = Path(a.data_root)
    cfg.batch_size, cfg.num_workers, cfg.max_per_class = a.batch_size, a.num_workers, a.max_per_class
    return evaluate(cfg, Path(a.ckpt), a.split)


if __name__ == "__main__":
    main()
