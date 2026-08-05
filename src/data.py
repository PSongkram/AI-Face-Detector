"""Datasets, transforms and dataloaders.

Expected layout on disk:

    data/real_vs_fake/real-vs-fake/
        train/fake/*.jpg   train/real/*.jpg
        valid/fake/*.jpg   valid/real/*.jpg
        test/fake/*.jpg    test/real/*.jpg
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.config import IMAGENET_MEAN, IMAGENET_STD, Config


class RandomJPEG:
    def __init__(self, prob: float = 0.5, quality: tuple[int, int] = (40, 95)):
        self.prob = prob
        self.qmin, self.qmax = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return img
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=random.randint(self.qmin, self.qmax))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscale:
    def __init__(self, prob: float = 0.3, scale: tuple[float, float] = (0.4, 0.9)):
        self.prob = prob
        self.smin, self.smax = scale

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return img
        w, h = img.size
        s = random.uniform(self.smin, self.smax)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def build_transforms(cfg: Config, train: bool) -> transforms.Compose:
    if not train:
        return transforms.Compose([
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    ops: list = [transforms.Resize((cfg.img_size, cfg.img_size))]
    if cfg.aug_hflip:
        ops.append(transforms.RandomHorizontalFlip())
    if cfg.aug_color_jitter > 0:
        cj = cfg.aug_color_jitter
        ops.append(transforms.ColorJitter(brightness=cj, contrast=cj, saturation=cj))
    if cfg.aug_downscale_prob > 0:
        ops.append(RandomDownscale(cfg.aug_downscale_prob))
    if cfg.aug_jpeg_prob > 0:
        ops.append(RandomJPEG(cfg.aug_jpeg_prob, cfg.aug_jpeg_quality))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def _subsample(ds: ImageFolder, max_per_class: int | None, seed: int):
    if max_per_class is None:
        return ds
    by_class: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(ds.samples):
        by_class.setdefault(label, []).append(idx)
    rng = random.Random(seed)
    keep: list[int] = []
    for label in sorted(by_class):
        idxs = by_class[label]
        rng.shuffle(idxs)
        keep.extend(idxs[:max_per_class])
    keep.sort()
    return Subset(ds, keep)


def build_dataset(cfg: Config, split: str) -> tuple[object, list[str]]:
    split_dir = Path(cfg.data_root) / getattr(cfg, f"{split}_dir")
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Split directory not found: {split_dir}\n"
            "Download the dataset first — see scripts/get_data.py or the README."
        )
    is_train = split == "train"
    base = ImageFolder(str(split_dir), transform=build_transforms(cfg, train=is_train))
    if len(base) == 0:
        raise RuntimeError(f"No images found under {split_dir}")
    ds = _subsample(base, cfg.max_per_class, cfg.seed)
    return ds, base.classes


class JPEGDegrade:
    def __init__(self, quality: int):
        self.quality = int(quality)

    def __call__(self, img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def __repr__(self) -> str:
        return f"JPEGDegrade(q={self.quality})"


class Downscale:
    def __init__(self, factor: float):
        self.factor = float(factor)

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        small = img.resize(
            (max(8, int(w * self.factor)), max(8, int(h * self.factor))), Image.BILINEAR
        )
        return small.resize((w, h), Image.BILINEAR)

    def __repr__(self) -> str:
        return f"Downscale(f={self.factor})"


def build_eval_transform(cfg: Config, degradation=None) -> transforms.Compose:
    ops: list = []
    if degradation is not None:
        ops.append(degradation)
    ops += [
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def build_degraded_loader(cfg: Config, split: str, degradation=None):
    split_dir = Path(cfg.data_root) / getattr(cfg, f"{split}_dir")
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    base = ImageFolder(str(split_dir), transform=build_eval_transform(cfg, degradation))
    if len(base) == 0:
        raise RuntimeError(f"No images found under {split_dir}")
    ds = _subsample(base, cfg.max_per_class, cfg.seed)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, base.classes


def build_flat_loader(cfg: Config, root: Path | str, degradation=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"OOD directory not found: {root}\n"
            "Expected {fake,real} subdirectories — see PLAN.md Phase 3."
        )
    base = ImageFolder(str(root), transform=build_eval_transform(cfg, degradation))
    if len(base) == 0:
        raise RuntimeError(f"No images found under {root}")
    ds = _subsample(base, cfg.max_per_class, cfg.seed)
    indices = ds.indices if isinstance(ds, Subset) else list(range(len(base)))
    paths = [base.samples[i][0] for i in indices]
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, base.classes, paths


def build_loader(cfg: Config, split: str) -> tuple[DataLoader, list[str]]:
    ds, class_names = build_dataset(cfg, split)
    is_train = split == "train"
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=is_train,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train,
    )
    return loader, class_names