"""Audit what the model actually looks at.

Two outputs:
  artifacts/gradcam_grid.png    contact sheet: correct AND incorrect predictions,
                                original above, Grad-CAM overlay below
  artifacts/gradcam_stats.json  numeric attention statistics

Usage:
    python scripts/gradcam_audit.py --ckpt artifacts/best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np 
import torch  
from PIL import Image  
from torch.utils.data import DataLoader, Subset  
from torchvision.datasets import ImageFolder  

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config 
from src.data import _subsample, build_eval_transform  
from src.gradcam import GradCAM, overlay_heatmap  
from src.model import gradcam_target_layer, load_checkpoint 

BORDER_FRAC = 0.15  # outer 15% on each side counts as "border"

def border_mask(h: int, w: int, frac: float = BORDER_FRAC) -> np.ndarray:
    """Boolean mask, True on the outer frame."""
    m = np.ones((h, w), dtype=bool)
    bh, bw = int(round(h * frac)), int(round(w * frac))
    if bh > 0 and bw > 0 and 2 * bh < h and 2 * bw < w:
        m[bh : h - bh, bw : w - bw] = False
    return m


def cam_attention_stats(cam: np.ndarray, frac: float = BORDER_FRAC) -> dict:
    cam = np.asarray(cam, dtype=np.float64)
    if cam.ndim == 3:
        cam = cam[0]
    total = cam.sum()
    if total <= 0:
        return {"border_ratio": float("nan"), "border_mass": float("nan"), "top10_mass": float("nan")}

    mask = border_mask(*cam.shape, frac=frac)
    border_area = mask.mean()
    border_mass = float(cam[mask].sum() / total)
    ratio = border_mass / border_area if border_area > 0 else float("nan")

    flat = np.sort(cam.ravel())[::-1]
    k = max(1, int(round(0.10 * flat.size)))
    top10 = float(flat[:k].sum() / total)

    return {"border_ratio": float(ratio), "border_mass": border_mass, "top10_mass": top10}


def summarise_stats(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out = {}
    for key in ("border_ratio", "border_mass", "top10_mass"):
        vals = np.array([r[key] for r in rows if np.isfinite(r[key])])
        out[key] = {
            "mean": float(vals.mean()) if vals.size else float("nan"),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else float("nan"),
            "n": int(vals.size),
        }
    return out


class OccludeRegion:
    """Grey out a region covering a SPECIFIED FRACTION OF THE IMAGE AREA.

    `region`:
        border  ring of the given area, hugging the edges
        centre  centred square of the given area
        random  square of the given area at a random position — the control. It
                absorbs the "greying out pixels is itself weird" effect, so a real
                border dependency has to beat it, not just beat zero.
    """

    def __init__(self, region: str, area: float = 0.20, seed: int | None = 0):
        if region not in {"border", "centre", "random"}:
            raise ValueError("region must be 'border', 'centre' or 'random'")
        if not 0.0 < area < 1.0:
            raise ValueError("area must be in (0, 1)")
        self.region = region
        self.area = area
        self.rng = np.random.default_rng(seed)

    def mask(self, h: int, w: int) -> np.ndarray:
        m = np.zeros((h, w), dtype=bool)
        if self.region == "border":
            side = np.sqrt(1.0 - self.area)
            bh, bw = int(round(h * (1 - side) / 2)), int(round(w * (1 - side) / 2))
            m[:] = True
            if bh > 0 and bw > 0 and 2 * bh < h and 2 * bw < w:
                m[bh : h - bh, bw : w - bw] = False
            return m
        side = np.sqrt(self.area)
        sh, sw = max(1, int(round(h * side))), max(1, int(round(w * side)))
        if self.region == "centre":
            top, left = (h - sh) // 2, (w - sw) // 2
        else:
            top = int(self.rng.integers(0, max(1, h - sh + 1)))
            left = int(self.rng.integers(0, max(1, w - sw + 1)))
        m[top : top + sh, left : left + sw] = True
        return m

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        a = np.asarray(img).copy()
        a[self.mask(*a.shape[:2])] = 128
        return Image.fromarray(a)

    def __repr__(self) -> str:
        return f"OccludeRegion({self.region}, area={self.area})"

OCCLUSION_AREAS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.30, 0.50]
SATURATION_FLOOR = 0.60  # below this the model is too broken for the comparison to mean anything


def pick_informative(sweep: list[dict], margin: float = 3.0) -> dict | None:
    def diff(r: dict) -> float:
        return r["border"]["drop_pp"] - r["centre"]["drop_pp"]

    candidates = [r for r in sweep if abs(diff(r)) >= margin]
    return max(candidates, key=lambda r: abs(diff(r))) if candidates else None


def all_saturated(sweep: list[dict], floor: float = SATURATION_FLOOR) -> bool:
    return all(
        max(r["border"]["accuracy"], r["centre"]["accuracy"]) <= floor for r in sweep
    ) and bool(sweep)


def interpret_occlusion(row: dict | None, margin: float = 3.0, sweep: list | None = None) -> str:
    if row is None:
        if sweep is not None and all_saturated(sweep):
            return (
                "INDETERMINATE — every occlusion size drove BOTH regions to chance, so "
                "the test cannot separate region importance from the distribution shift "
                "of greying out pixels. Try smaller areas."
            )
        return (
            "AMBIGUOUS — no occlusion size separated border from centre by more than "
            f"{margin:.0f} pp; the model draws on both roughly equally"
        )
    db, dc = row["border"]["drop_pp"], row["centre"]["drop_pp"]
    dr = row.get("random", {}).get("drop_pp", 0.0)
    diff = db - dc
    if diff >= margin:
        caveat = (
            "" if db > dr + margin
            else " — but no worse than a random patch of the same size, so treat with caution"
        )
        return (
            f"L-04 SUPPORTED — at {row['area']:.0%} occlusion, hiding the border costs "
            f"{db:.1f} pp vs {dc:.1f} pp for an equal-area centre patch{caveat}"
        )
    caveat = (
        "" if dc > dr + margin
        else " — but no worse than a random patch of the same size, so treat with caution"
    )
    return (
        f"L-04 NOT SUPPORTED — at {row['area']:.0%} occlusion, hiding the centre costs "
        f"{dc:.1f} pp vs {db:.1f} pp for the border; the model relies on the face{caveat}"
    )


def describe_attention(border_ratio_mean: float) -> str:
    """Secondary, descriptive only. See the method note at the top of this file."""
    if not np.isfinite(border_ratio_mean):
        return "no usable heatmaps"
    if border_ratio_mean >= 1.25:
        return f"Grad-CAM mass skews to the borders ({border_ratio_mean:.2f})"
    if border_ratio_mean <= 0.85:
        return f"Grad-CAM mass skews centrally ({border_ratio_mean:.2f})"
    return f"Grad-CAM mass close to uniform ({border_ratio_mean:.2f})"


def load_split(cfg: Config, split: str, degradation=None):
    split_dir = Path(cfg.data_root) / getattr(cfg, f"{split}_dir")
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    base = ImageFolder(str(split_dir), transform=build_eval_transform(cfg, degradation))
    ds = _subsample(base, cfg.max_per_class, cfg.seed)
    indices = ds.indices if isinstance(ds, Subset) else list(range(len(base)))
    paths = [base.samples[i][0] for i in indices]
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return loader, paths, base.classes


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def build_cells(labels, preds, class_names, rng, n_per_cell):
    """Four buckets: each class, correct and incorrect."""
    cells = {}
    for ci, cname in enumerate(class_names):
        for ok in (True, False):
            sel = np.where((labels == ci) & ((preds == labels) == ok))[0]
            rng.shuffle(sel)
            cells[f"{cname}_{'correct' if ok else 'wrong'}"] = sel[:n_per_cell].tolist()
    return cells


def main(argv=None) -> int:
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=str, default=str(cfg.ckpt_path))
    ap.add_argument("--data-root", type=str, default=str(cfg.data_root))
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--max-per-class", type=int, default=1000,
                    help="subsample the split before scoring")
    ap.add_argument("--n-per-cell", type=int, default=5,
                    help="images shown per bucket in the contact sheet")
    ap.add_argument("--stat-samples", type=int, default=160,
                    help="images used for the numeric attention statistics")
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--artifacts-dir", type=str, default=str(cfg.artifacts_dir))
    ap.add_argument("--seed", type=int, default=cfg.seed)
    a = ap.parse_args(argv)

    ckpt_path = Path(a.ckpt)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    cfg.data_root = Path(a.data_root)
    cfg.batch_size, cfg.num_workers = a.batch_size, a.num_workers
    cfg.max_per_class = a.max_per_class
    cfg.artifacts_dir = Path(a.artifacts_dir)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.to(device)
    cfg.img_size = int(ckpt.get("img_size", cfg.img_size))
    arch = ckpt.get("arch", "resnet18")
    target_layer = gradcam_target_layer(model, arch)

    loader, paths, class_names = load_split(cfg, a.split)
    if ckpt.get("class_names") and ckpt["class_names"] != class_names:
        raise RuntimeError(f"Checkpoint classes {ckpt['class_names']} != dataset {class_names}")

    print(f"Device: {device} | {len(paths)} images | classes {class_names}")
    probs, labels = predict_all(model, loader, device)
    preds = probs.argmax(axis=1)
    print(f"Accuracy on this subsample: {(preds == labels).mean():.4f}")

    tf = build_eval_transform(cfg, None)
    rng = np.random.default_rng(a.seed)

    def cam_for(idx: int):
        img = Image.open(paths[idx]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with GradCAM(model, target_layer) as cam_fn:
            cam = cam_fn(x, class_idx=int(preds[idx]), upsample_to=(cfg.img_size, cfg.img_size))
        return img, cam[0].cpu().numpy()

    stat_idx = rng.permutation(len(paths))[: a.stat_samples]
    per_group: dict[str, list[dict]] = {}
    all_rows: list[dict] = []
    print(f"Computing attention statistics over {len(stat_idx)} images...")
    for idx in stat_idx:
        _, cam = cam_for(int(idx))
        row = cam_attention_stats(cam)
        all_rows.append(row)
        key = f"{class_names[labels[idx]]}_{'correct' if preds[idx] == labels[idx] else 'wrong'}"
        per_group.setdefault(key, []).append(row)

    overall = summarise_stats(all_rows)

    base_acc = float((preds == labels).mean())
    print(f"\nOcclusion sweep (equal-area regions, baseline {base_acc:.4f}):")
    print(f"  {'area':>6}{'border':>10}{'centre':>10}{'random':>10}{'B-C diff':>9}   note")
    sweep = []
    for area in OCCLUSION_AREAS:
        row = {"area": area}
        for region in ("border", "centre", "random"):
            oc_loader, _, _ = load_split(cfg, a.split, OccludeRegion(region, area, seed=a.seed))
            oc_probs, oc_labels = predict_all(model, oc_loader, device)
            acc = float((oc_probs.argmax(axis=1) == oc_labels).mean())
            row[region] = {"accuracy": acc, "drop_pp": (base_acc - acc) * 100}
        both_dead = max(row["border"]["accuracy"], row["centre"]["accuracy"]) <= SATURATION_FLOOR
        row["both_at_chance"] = bool(both_dead)
        row["diff_pp"] = row["border"]["drop_pp"] - row["centre"]["drop_pp"]
        sweep.append(row)
        print(
            f"  {area:>6.0%}{row['border']['accuracy']:>10.4f}{row['centre']['accuracy']:>10.4f}"
            f"{row['random']['accuracy']:>10.4f}{row['diff_pp']:>+9.1f}"
            f"   {'both at chance' if both_dead else ''}"
        )

    informative = pick_informative(sweep)
    verdict = interpret_occlusion(informative, sweep=sweep)

    stats = {
        "ckpt": str(ckpt_path),
        "split": a.split,
        "n_scored": int(len(paths)),
        "accuracy": float((preds == labels).mean()),
        "border_frac": BORDER_FRAC,
        "occlusion": {
            "baseline_accuracy": base_acc,
            "saturation_floor": SATURATION_FLOOR,
            "sweep": sweep,
            "informative_area": informative["area"] if informative else None,
        },
        "attention": overall,
        "attention_note": describe_attention(overall["border_ratio"]["mean"])
        + " — descriptive only; see the method note in this script, this statistic "
          "failed a ground-truth check and does not decide L-04",
        "by_group": {k: summarise_stats(v) for k, v in sorted(per_group.items())},
        "verdict": verdict,
    }
    (cfg.artifacts_dir / "gradcam_stats.json").write_text(json.dumps(stats, indent=2))

    cells = build_cells(labels, preds, class_names, rng, a.n_per_cell)
    blocks = [(k, v) for k, v in cells.items() if v]
    ncol = max((len(v) for _, v in blocks), default=1)
    fig, axes = plt.subplots(
        2 * len(blocks), ncol, figsize=(2.3 * ncol, 2.6 * len(blocks) * 2), squeeze=False
    )
    for ax in axes.ravel():
        ax.axis("off")

    for b, (name, idxs) in enumerate(blocks):
        for c, idx in enumerate(idxs):
            img, cam = cam_for(int(idx))
            st = cam_attention_stats(cam)
            axes[2 * b][c].imshow(img)
            axes[2 * b][c].set_title(
                f"{name}\np({class_names[preds[idx]]})={probs[idx][preds[idx]]:.2f}", fontsize=7
            )
            axes[2 * b + 1][c].imshow(overlay_heatmap(img, cam, alpha=a.alpha))
            axes[2 * b + 1][c].set_title(f"border_ratio {st['border_ratio']:.2f}", fontsize=7)

    fig.suptitle(
        f"Grad-CAM audit — {ckpt_path.name}\n{verdict}\n"
        f"(border_ratio shown per panel is descriptive only; the verdict comes from "
        f"the occlusion test)",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_png = cfg.artifacts_dir / "gradcam_grid.png"
    fig.savefig(out_png, dpi=110)
    plt.close(fig)

    print("\n" + "=" * 70)
    print(f"{'group':<18}{'border_ratio':>14}{'top10_mass':>13}{'n':>6}")
    print("-" * 70)
    for k, v in stats["by_group"].items():
        print(f"{k:<18}{v['border_ratio']['mean']:>14.3f}{v['top10_mass']['mean']:>13.3f}{v['border_ratio']['n']:>6}")
    o = overall["border_ratio"]
    print("-" * 70)
    print(f"{'OVERALL':<18}{o['mean']:>14.3f}{overall['top10_mass']['mean']:>13.3f}{o['n']:>6}")
    print("=" * 70)
    print(f"(attention numbers are descriptive only: {describe_attention(o['mean'])})")
    if informative is None:
        print("\nNo occlusion size separated the two regions.")
    else:
        print(f"\nDeciding on the most separating occlusion: {informative['area']:.0%}")
    print(f"\nVERDICT: {verdict}")
    print(f"\nWrote {cfg.artifacts_dir / 'gradcam_stats.json'}\nWrote {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())