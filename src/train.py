"""Fine-tune a CNN to separate real from AI-generated faces.

    python -m src.train --epochs 5 --max-per-class 5000

Writes artifacts/best.pt (selected on validation AUC) and artifacts/history.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.data import build_loader
from src.model import build_model, param_groups


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, log_every=50):
    train = optimizer is not None
    model.train(train)
    total_loss, n, correct = 0.0, 0, 0
    all_probs, all_targets = [], []

    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        use_amp = scaler is not None and device.type == "cuda"

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        n += bs
        probs = torch.softmax(logits.float(), dim=1)
        correct += (probs.argmax(1) == y).sum().item()
        all_probs.append(probs[:, 1].detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())

        if train and log_every and step % log_every == 0:
            print(f"    step {step:>5}/{len(loader)}  loss {loss.item():.4f}", flush=True)

    probs = np.concatenate(all_probs) if all_probs else np.array([])
    targets = np.concatenate(all_targets) if all_targets else np.array([])
    try:
        auc = float(roc_auc_score(targets, probs)) if len(np.unique(targets)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    return {"loss": total_loss / max(n, 1), "acc": correct / max(n, 1), "auc": auc}


def main(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, class_names = build_loader(cfg, "train")
    val_loader, val_classes = build_loader(cfg, "val")
    if class_names != val_classes:
        raise RuntimeError(f"Class mismatch between splits: {class_names} vs {val_classes}")
    cfg.class_names = class_names
    print(f"Classes: {class_names}  (index = position in this list)")
    print(f"Robustness aug: jpeg_prob={cfg.aug_jpeg_prob} downscale_prob={cfg.aug_downscale_prob}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = build_model(cfg.arch, len(class_names), cfg.pretrained, cfg.freeze_backbone, cfg.dropout)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        param_groups(model, cfg.arch, cfg.lr, cfg.backbone_lr_mult), weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    scaler = torch.amp.GradScaler(device.type) if (cfg.amp and device.type == "cuda") else None

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    history, best_auc = [], -1.0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{cfg.epochs}")
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "train": tr, "val": va, "secs": round(time.time() - t0, 1)}
        history.append(row)
        print(f"  train loss {tr['loss']:.4f} acc {tr['acc']:.4f} auc {tr['auc']:.4f}")
        print(f"  val   loss {va['loss']:.4f} acc {va['acc']:.4f} auc {va['auc']:.4f}  ({row['secs']}s)")

        score = va["auc"] if not np.isnan(va["auc"]) else va["acc"]
        if score > best_auc:
            best_auc = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "arch": cfg.arch,
                    "class_names": class_names,
                    "img_size": cfg.img_size,
                    "dropout": cfg.dropout,
                    "epoch": epoch,
                    "val_metrics": va,
                    "config": cfg.to_dict(),
                },
                cfg.ckpt_path,
            )
            print(f"  ** saved {cfg.ckpt_path} (val score {score:.4f})")

    (cfg.artifacts_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"\nDone. Best val score: {best_auc:.4f}")
    return {"history": history, "best": best_auc}


def parse_args(argv=None) -> Config:
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=str, default=str(cfg.data_root))
    ap.add_argument("--arch", type=str, default=cfg.arch)
    ap.add_argument("--epochs", type=int, default=cfg.epochs)
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--lr", type=float, default=cfg.lr)
    ap.add_argument("--img-size", type=int, default=cfg.img_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--max-per-class", type=int, default=cfg.max_per_class)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--ckpt-name", type=str, default=cfg.ckpt_name,
                    help="checkpoint filename, e.g. no_aug.pt (avoids overwriting best.pt)")
    ap.add_argument("--jpeg-prob", type=float, default=cfg.aug_jpeg_prob,
                    help="probability of JPEG re-encode augmentation; 0 disables it")
    ap.add_argument("--downscale-prob", type=float, default=cfg.aug_downscale_prob,
                    help="probability of downscale augmentation; 0 disables it")
    ap.add_argument("--no-robustness-aug", action="store_true",
                    help="shorthand for --jpeg-prob 0 --downscale-prob 0 (Phase 2 ablation)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=cfg.seed)
    a = ap.parse_args(argv)

    from pathlib import Path

    cfg.data_root = Path(a.data_root)
    cfg.arch, cfg.epochs, cfg.batch_size = a.arch, a.epochs, a.batch_size
    cfg.lr, cfg.img_size, cfg.num_workers = a.lr, a.img_size, a.num_workers
    cfg.max_per_class, cfg.seed = a.max_per_class, a.seed
    cfg.freeze_backbone = a.freeze_backbone
    cfg.pretrained = not a.no_pretrained
    cfg.ckpt_name = a.ckpt_name
    cfg.aug_jpeg_prob = a.jpeg_prob
    cfg.aug_downscale_prob = a.downscale_prob
    if a.no_robustness_aug:
        cfg.aug_jpeg_prob = 0.0
        cfg.aug_downscale_prob = 0.0
    return cfg


if __name__ == "__main__":
    main(parse_args())