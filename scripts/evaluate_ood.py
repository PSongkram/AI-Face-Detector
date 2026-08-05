from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), str(ROOT / "scripts")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from ood_manifest import ManifestError, parse_filename  

from src.config import Config  
from src.data import build_flat_loader  
from src.model import load_checkpoint 

MIN_RELIABLE_N = 15  


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (lo, hi) in [0, 1]."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def group_report(correct: np.ndarray, key: str) -> dict:
    n, k = int(correct.size), int(correct.sum())
    lo, hi = wilson_ci(k, n)
    return {
        "group": key,
        "n": n,
        "correct": k,
        "accuracy": (k / n) if n else float("nan"),
        "ci95": [lo, hi],
        "reliable": n >= MIN_RELIABLE_N,
    }


def breakdown(correct: np.ndarray, values: list, label: str) -> dict:
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(values):
        buckets[str(v)].append(i)
    rows = [group_report(correct[idx], k) for k, idx in sorted(buckets.items())]
    return {"field": label, "rows": rows}


def main(argv=None) -> int:
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=str, default=str(cfg.ckpt_path))
    ap.add_argument("--dir", type=str, default=str(ROOT / "data" / "ood"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--artifacts-dir", type=str, default=str(cfg.artifacts_dir))
    ap.add_argument("--baseline-accuracy", type=float, default=None,
                    help="in-distribution accuracy to compare against, e.g. 0.9326")
    a = ap.parse_args(argv)

    ckpt_path = Path(a.ckpt)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    cfg.batch_size, cfg.num_workers = a.batch_size, a.num_workers
    cfg.artifacts_dir = Path(a.artifacts_dir)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.to(device)
    cfg.img_size = int(ckpt.get("img_size", cfg.img_size))

    loader, class_names, paths = build_flat_loader(cfg, a.dir)
    if ckpt.get("class_names") and ckpt["class_names"] != class_names:
        raise RuntimeError(
            f"Checkpoint classes {ckpt['class_names']} != OOD classes {class_names}. "
            "Labels would be inverted; refusing to report bogus metrics."
        )

    probs, y_true = predict(model, loader, device)
    y_pred = probs.argmax(axis=1)
    correct = (y_pred == y_true).astype(int)

    n = int(len(y_true))
    acc = float(correct.mean())
    lo, hi = wilson_ci(int(correct.sum()), n)
    auc = float(roc_auc_score(y_true, probs[:, 1])) if len(np.unique(y_true)) > 1 else float("nan")
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    tags, tag_errors = [], []
    for p in paths:
        try:
            tags.append(parse_filename(Path(p).name))
        except ManifestError as e:
            tag_errors.append(str(e))
            tags.append(None)
    tagged = np.array([t is not None for t in tags])

    breakdowns = []
    if tagged.any():
        idx = np.where(tagged)[0]
        sub = correct[idx]
        for field, fn in [
            ("class", lambda i: class_names[y_true[i]]),
            ("source", lambda i: tags[i]["source"]),
            ("demographic", lambda i: tags[i]["demographic"]),
            ("style", lambda i: tags[i]["style"]),
            ("off_centre", lambda i: tags[i]["off_centre"]),
        ]:
            breakdowns.append(breakdown(sub, [fn(i) for i in idx], field))

    report = {
        "ckpt": str(ckpt_path),
        "ood_dir": str(a.dir),
        "n_samples": n,
        "class_names": class_names,
        "accuracy": acc,
        "accuracy_ci95": [lo, hi],
        "roc_auc": auc,
        "per_class": {
            name: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i])}
            for i, name in enumerate(class_names)
        },
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": cm.tolist(),
        "breakdowns": breakdowns,
        "min_reliable_n": MIN_RELIABLE_N,
        "untagged_files": tag_errors,
    }
    if a.baseline_accuracy is not None:
        report["baseline_accuracy"] = a.baseline_accuracy
        report["generalization_gap_pp"] = (a.baseline_accuracy - acc) * 100
        report["gap_significant"] = bool(a.baseline_accuracy > hi)

    out = cfg.artifacts_dir / "ood_metrics.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"\nOOD set: {n} images from {a.dir}")
    print(f"Accuracy {acc:.4f}  95% CI [{lo:.4f}, {hi:.4f}]   AUC {auc:.4f}")
    if a.baseline_accuracy is not None:
        verdict = "clearly below baseline" if report["gap_significant"] else "NOT distinguishable from baseline"
        print(f"Baseline {a.baseline_accuracy:.4f} -> gap {report['generalization_gap_pp']:+.2f} pp ({verdict})")
    print("\nConfusion matrix (rows = truth):")
    for i, name in enumerate(class_names):
        print(f"  true {name:<6}" + "".join(f"{v:>8}" for v in cm[i]))

    for b in breakdowns:
        print(f"\nBy {b['field']}:")
        print(f"  {'group':<16}{'n':>4}{'acc':>8}{'95% CI':>18}")
        for r in b["rows"]:
            mark = "" if r["reliable"] else "  (directional)"
            ci = f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
            print(f"  {r['group']:<16}{r['n']:>4}{r['accuracy']:>8.3f}{ci:>18}{mark}")

    if tag_errors:
        print(f"\n{len(tag_errors)} file(s) could not be tagged and are excluded from breakdowns:")
        for e in tag_errors[:5]:
            print(f"  - {e}")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
