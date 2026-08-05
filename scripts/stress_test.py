"""measure how accuracy degrades under compression and downscaling.

Single model:

    python scripts/stress_test.py --ckpt artifacts/best.pt --max-per-class 2000

Ablation — two models on the same axes:

    python scripts/stress_test.py \
        --ckpt augmented=artifacts/best.pt \
        --ckpt no-aug=artifacts/no_aug.pt \
        --max-per-class 2000

Writes artifacts/robustness.json and artifacts/robustness.png.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
import torch 
from sklearn.metrics import accuracy_score, roc_auc_score  

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config 
from src.data import Downscale, JPEGDegrade, build_degraded_loader, build_flat_loader  
from torchvision import transforms  
from src.model import load_checkpoint  

JPEG_QUALITIES = [95, 85, 75, 65, 55, 45, 35, 25]
DOWNSCALE_FACTORS = [0.9, 0.75, 0.6, 0.5, 0.35, 0.25]

COMPOUND_CONDITIONS = [
    ("mild", 0.75, 75),
    ("moderate", 0.5, 65),
    ("heavy", 0.5, 45),
    ("severe", 0.35, 35),
    ("extreme", 0.25, 25),
]


@torch.no_grad()
def score_loader(model, loader, device) -> dict:
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu().numpy())
        targets.append(y.numpy())
    probs = np.concatenate(probs)
    y_true = np.concatenate(targets)
    y_pred = probs.argmax(axis=1)
    auc = (
        float(roc_auc_score(y_true, probs[:, 1]))
        if len(np.unique(y_true)) > 1
        else float("nan")
    )
    recalls = {}
    for cls in (0, 1):
        mask = y_true == cls
        recalls[int(cls)] = float((y_pred[mask] == cls).mean()) if mask.any() else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": auc,
        "n": int(len(y_true)),
        "recall_class0": recalls[0],
        "recall_class1": recalls[1],
        "n_class0": int((y_true == 0).sum()),
    }


def sweep_one_model(cfg: Config, ckpt_path: Path, split: str, device, ood_dir: str | None = None) -> dict:
    model, ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.to(device)
    cfg.img_size = int(ckpt.get("img_size", cfg.img_size))

    conditions: list[tuple[str, str, float | int, object]] = [("clean", "clean", 100, None)]
    conditions += [("jpeg", f"jpeg_q{q}", q, JPEGDegrade(q)) for q in JPEG_QUALITIES]
    conditions += [("downscale", f"scale_{f}", f, Downscale(f)) for f in DOWNSCALE_FACTORS]
    conditions += [
        ("compound", f"compound_{name}", name, transforms.Compose([Downscale(f), JPEGDegrade(q)]))
        for name, f, q in COMPOUND_CONDITIONS
    ]

    results = {}
    for axis, name, value, degradation in conditions:
        if ood_dir:
            loader, classes, _ = build_flat_loader(cfg, ood_dir, degradation)
        else:
            loader, classes = build_degraded_loader(cfg, split, degradation)
        if ckpt.get("class_names") and ckpt["class_names"] != classes:
            raise RuntimeError(
                f"Checkpoint classes {ckpt['class_names']} != dataset classes {classes}"
            )
        m = score_loader(model, loader, device)
        m.update({"axis": axis, "value": value})
        results[name] = m
        detect = f"  detected {int(round(m['recall_class0'] * m['n_class0']))}/{m['n_class0']} fake"
        print(f"  {name:<16} acc {m['accuracy']:.4f}  auc {m['auc']:.4f}{detect}")
    return results


def summarise(results: dict) -> dict:
    clean = results["clean"]["accuracy"]
    jpeg = [v["accuracy"] for v in results.values() if v["axis"] == "jpeg"]
    down = [v["accuracy"] for v in results.values() if v["axis"] == "downscale"]
    comp = [v["accuracy"] for v in results.values() if v["axis"] == "compound"]
    detect = [v["recall_class0"] for v in results.values() if "recall_class0" in v]
    worst_jpeg = min(jpeg) if jpeg else float("nan")
    worst_any = min([v["accuracy"] for v in results.values()])
    return {
        "clean_accuracy": clean,
        "mean_jpeg_accuracy": float(np.mean(jpeg)) if jpeg else float("nan"),
        "mean_downscale_accuracy": float(np.mean(down)) if down else float("nan"),
        "mean_compound_accuracy": float(np.mean(comp)) if comp else float("nan"),
        "worst_jpeg_accuracy": worst_jpeg,
        "worst_case_accuracy": float(worst_any),
        "worst_case_drop_pp": float((clean - worst_any) * 100),
        "clean_detection_rate": results["clean"].get("recall_class0", float("nan")),
        "best_detection_rate": float(np.nanmax(detect)) if detect else float("nan"),
        "any_detection_under_degradation": bool(
            detect and np.nanmax(detect) > results["clean"].get("recall_class0", 0.0)
        ),
    }


def compare_models(all_results: dict) -> dict:
    labels = list(all_results)
    if len(labels) < 2:
        return {}
    ref = labels[0]
    out: dict = {}
    for other in labels[1:]:
        rows = {}
        for name, m_ref in all_results[ref]["results"].items():
            m_oth = all_results[other]["results"].get(name)
            if m_oth is None:
                continue
            p1, p2 = m_ref["accuracy"], m_oth["accuracy"]
            n1, n2 = m_ref["n"], m_oth["n"]
            se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
            z = (p1 - p2) / se if se > 0 else 0.0
            pval = math.erfc(abs(z) / math.sqrt(2))
            rows[name] = {
                "axis": m_ref["axis"],
                "gap_pp": float((p1 - p2) * 100),
                "z": float(z),
                "p_value": float(pval),
                "significant": bool(pval < 0.05),
            }
        clean = rows.get("clean")
        out[f"{ref}_vs_{other}"] = {
            "conditions": rows,
            "clean_comparable": (not clean["significant"]) if clean else None,
        }
    return out


def plot(all_results: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for label, res in all_results.items():
        clean = res["results"]["clean"]["accuracy"]

        q = sorted(
            [(v["value"], v["accuracy"]) for v in res["results"].values() if v["axis"] == "jpeg"]
        )
        axes[0].plot([p[0] for p in q], [p[1] for p in q], marker="o", label=label)

        d = sorted(
            [
                (v["value"], v["accuracy"])
                for v in res["results"].values()
                if v["axis"] == "downscale"
            ]
        )
        axes[1].plot([p[0] for p in d], [p[1] for p in d], marker="s", label=label)

        for ax in axes:
            ax.axhline(clean, linestyle=":", linewidth=1, alpha=0.5)

    names = [f"compound_{n}" for n, _, _ in COMPOUND_CONDITIONS]
    present = [n for n in names if all(n in r["results"] for r in all_results.values())]
    if present:
        width = 0.8 / max(len(all_results), 1)
        xs = np.arange(len(present))
        for i, (label, res) in enumerate(all_results.items()):
            vals = [res["results"][n]["accuracy"] for n in present]
            axes[2].bar(xs + i * width, vals, width, label=label)
        axes[2].set_xticks(xs + width * (len(all_results) - 1) / 2)
        axes[2].set_xticklabels([n.replace("compound_", "") for n in present])
    axes[2].set_xlabel("Compound: downscale + JPEG (as a real upload)")
    axes[2].set_title("Robustness to combined degradation")

    axes[0].set_xlabel("JPEG quality (lower = more compressed)")
    axes[0].invert_xaxis()
    axes[0].set_title("Robustness to JPEG compression")
    axes[1].set_xlabel("Downscale factor (lower = more detail lost)")
    axes[1].invert_xaxis()
    axes[1].set_title("Robustness to resolution loss")
    for ax in axes:
        ax.set_ylabel("Accuracy")
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle("Dotted line = that model's clean accuracy · dashed = chance", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_ckpt_arg(raw: str) -> tuple[str, Path]:
    if "=" in raw:
        label, path = raw.split("=", 1)
        return label.strip(), Path(path.strip())
    p = Path(raw)
    return p.stem, p


def main(argv=None) -> int:
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True,
                    help="PATH or LABEL=PATH; repeat to compare models")
    ap.add_argument("--data-root", type=str, default=str(cfg.data_root))
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--ood-dir", type=str, default=None,
                    help="flat {fake,real} directory; overrides --data-root/--split (Phase 4b)")
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--max-per-class", type=int, default=2000,
                    help="subsample for speed; the sweep runs 15 evaluations per model")
    ap.add_argument("--artifacts-dir", type=str, default=str(cfg.artifacts_dir))
    a = ap.parse_args(argv)

    cfg.data_root = Path(a.data_root)
    cfg.batch_size, cfg.num_workers = a.batch_size, a.num_workers
    cfg.max_per_class = a.max_per_class
    cfg.artifacts_dir = Path(a.artifacts_dir)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | split: {a.split} | max-per-class: {cfg.max_per_class}")

    all_results = {}
    for raw in a.ckpt:
        label, path = parse_ckpt_arg(raw)
        if not path.exists():
            print(f"Checkpoint not found: {path}", file=sys.stderr)
            return 1
        print(f"\n=== {label}  ({path}) ===")
        results = sweep_one_model(cfg, path, a.split, device, ood_dir=a.ood_dir)
        all_results[label] = {"ckpt": str(path), "results": results, "summary": summarise(results)}

    comparison = compare_models(all_results)

    out_json = cfg.artifacts_dir / "robustness.json"
    out_png = cfg.artifacts_dir / "robustness.png"
    payload = dict(all_results)
    if comparison:
        payload["comparison"] = comparison
    out_json.write_text(json.dumps(payload, indent=2))
    plot(all_results, out_png)

    print("\n" + "=" * 68)
    print(f"{'model':<14}{'clean':>9}{'JPEG':>10}{'downscale':>11}{'compound':>10}{'worst':>9}")
    print("-" * 68)
    for label, res in all_results.items():
        m = res["summary"]
        print(
            f"{label:<14}{m['clean_accuracy']:>9.4f}{m['mean_jpeg_accuracy']:>10.4f}"
            f"{m['mean_downscale_accuracy']:>11.4f}{m['mean_compound_accuracy']:>10.4f}"
            f"{m['worst_case_accuracy']:>9.4f}"
        )
    print("=" * 68)

    print(f"\nDetection rate on the '{'fake'}' class (the number that matters on an OOD set):")
    for label, res in all_results.items():
        m = res["summary"]
        best = m["best_detection_rate"]
        moved = "YES" if m["any_detection_under_degradation"] else "no"
        print(
            f"  {label:<14} clean {m['clean_detection_rate']:.3f} -> best under any "
            f"degradation {best:.3f}   improved by degradation: {moved}"
        )

    for pair, comp in comparison.items():
        print(f"\n{pair}  (positive gap favours the first model)")
        if comp["clean_comparable"] is False:
            print("  WARNING: the two models differ significantly on CLEAN images.")
            print("  Any degradation gap below is confounded by overall model quality.")
        else:
            print("  Clean accuracy is comparable, so gaps below are attributable to the augmentation.")
        print(f"  {'condition':<20}{'gap pp':>9}{'z':>8}{'p':>12}")
        print("  " + "-" * 49)
        for name, row in comp["conditions"].items():
            star = " *" if row["significant"] else ""
            print(f"  {name:<20}{row['gap_pp']:>9.2f}{row['z']:>8.2f}{row['p_value']:>12.2e}{star}")
        print("  (* = p < 0.05)")
    print(f"Wrote {out_json}\nWrote {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())