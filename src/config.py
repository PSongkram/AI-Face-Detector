"""Central configuration.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path

# Repo root 
ROOT = Path(__file__).resolve().parents[1]

# ImageNet statistics 
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Config:
    # --- data ---
    data_root: Path = ROOT / "data" / "real_vs_fake" / "real-vs-fake"
    train_dir: str = "train"
    val_dir: str = "valid"
    test_dir: str = "test"
    img_size: int = 224
    num_workers: int = 4
    # Cap images per class per split (None = use all)
    max_per_class: int | None = None

    # --- model ---
    arch: str = "resnet18"          # resnet18 | resnet50 | efficientnet_b0
    pretrained: bool = True
    freeze_backbone: bool = False   # True = linear probe only (fast, weaker)
    dropout: float = 0.2

    # --- training ---
    epochs: int = 5
    batch_size: int = 64
    lr: float = 3e-4                # head LR
    backbone_lr_mult: float = 0.1   # backbone trains at lr * this
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    seed: int = 42
    amp: bool = True                # mixed precision, only used on CUDA

    # --- augmentation  ---
    aug_hflip: bool = True
    aug_jpeg_prob: float = 0.5      # random JPEG recompression
    aug_jpeg_quality: tuple[int, int] = (40, 95)
    aug_downscale_prob: float = 0.3  # simulate low-res uploads
    aug_color_jitter: float = 0.1

    # --- output ---
    artifacts_dir: Path = ROOT / "artifacts"
    ckpt_name: str = "best.pt"

    class_names: list[str] = field(default_factory=list)

    @property
    def ckpt_path(self) -> Path:
        return self.artifacts_dir / self.ckpt_name

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


DEFAULT = Config()
