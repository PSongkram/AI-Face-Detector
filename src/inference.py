"""Single-image inference + explanation, shared by the CLI and the Gradio app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.gradcam import GradCAM, overlay_heatmap
from src.model import gradcam_target_layer, load_checkpoint


class Predictor:
    def __init__(self, ckpt_path: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_checkpoint(ckpt_path, map_location=self.device)
        self.model.to(self.device).eval()

        self.class_names: list[str] = self.ckpt.get("class_names", ["fake", "real"])
        self.arch: str = self.ckpt.get("arch", "resnet18")
        self.img_size: int = int(self.ckpt.get("img_size", 224))
        self.tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.target_layer = gradcam_target_layer(self.model, self.arch)

    def _prep(self, image: Image.Image) -> torch.Tensor:
        return self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)

    @property
    def fake_index(self) -> int:
        """Index of the AI-generated class, whatever it got called on disk."""
        for i, name in enumerate(self.class_names):
            if name.lower() in {"fake", "ai", "generated", "ai-generated"}:
                return i
        return 0

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        probs = torch.softmax(self.model(self._prep(image)), dim=1)[0].cpu().numpy()
        scores = {name: float(p) for name, p in zip(self.class_names, probs)}
        top = int(np.argmax(probs))
        return {
            "label": self.class_names[top],
            "confidence": float(probs[top]),
            "fake_score": float(probs[self.fake_index]),
            "scores": scores,
        }

    def explain(self, image: Image.Image, class_idx: int | None = None, alpha: float = 0.45):
        """Return (overlay_image, raw_cam). Explains the predicted class by default."""
        x = self._prep(image)
        if class_idx is None:
            with torch.no_grad():
                class_idx = int(self.model(x).argmax(dim=1).item())
        with GradCAM(self.model, self.target_layer) as cam_fn:
            cam = cam_fn(x, class_idx=class_idx, upsample_to=(self.img_size, self.img_size))
        cam_np = cam[0].cpu().numpy()
        return overlay_heatmap(image, cam_np, alpha=alpha), cam_np

    def predict_and_explain(self, image: Image.Image, alpha: float = 0.45) -> dict:
        out = self.predict(image)
        overlay, cam = self.explain(image, alpha=alpha)
        out["overlay"] = overlay
        out["cam"] = cam
        return out


def _cli():
    import argparse
    import json

    from src.config import DEFAULT

    ap = argparse.ArgumentParser(description="Classify one image as real vs AI-generated.")
    ap.add_argument("image", type=str)
    ap.add_argument("--ckpt", type=str, default=str(DEFAULT.ckpt_path))
    ap.add_argument("--save-overlay", type=str, default=None)
    args = ap.parse_args()

    p = Predictor(args.ckpt)
    img = Image.open(args.image)
    res = p.predict_and_explain(img)
    if args.save_overlay:
        res["overlay"].save(args.save_overlay)
        print(f"Saved heatmap -> {args.save_overlay}")
    print(json.dumps({k: v for k, v in res.items() if k not in {"overlay", "cam"}}, indent=2))


if __name__ == "__main__":
    _cli()
