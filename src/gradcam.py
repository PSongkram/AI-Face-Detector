from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    # --- hooks ---
    def _save_activation(self, _module, _inp, out):
        self.activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    # --- lifecycle ---
    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # --- main entry point ---
    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int | torch.Tensor | None = None,
        upsample_to: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """x: (B, 3, H, W). Returns (B, h, w) heatmaps normalised to [0, 1]."""
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            if class_idx is None:
                target = logits.argmax(dim=1)
            elif isinstance(class_idx, int):
                target = torch.full((logits.size(0),), class_idx, dtype=torch.long, device=logits.device)
            else:
                target = class_idx.to(logits.device).long()
            score = logits.gather(1, target.view(-1, 1)).sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks captured nothing — is target_layer part of this model?")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)      # (B, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1))         # (B, h, w)

        if upsample_to is not None:
            cam = F.interpolate(
                cam.unsqueeze(1), size=upsample_to, mode="bilinear", align_corners=False
            ).squeeze(1)

        b = cam.size(0)
        flat = cam.view(b, -1)
        lo = flat.min(dim=1).values.view(b, 1, 1)
        hi = flat.max(dim=1).values.view(b, 1, 1)
        cam = (cam - lo) / (hi - lo + 1e-8)

        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()
        return cam.detach()

def _jet(x: np.ndarray) -> np.ndarray:
    """Approximate the 'jet' colormap for x in [0,1]. Returns uint8 RGB."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] heatmap over a PIL image, resizing the CAM to fit."""
    image = image.convert("RGB")
    cam = np.asarray(cam, dtype=np.float32)
    if cam.ndim == 3:
        cam = cam[0]
    cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8), mode="L")
    cam_img = cam_img.resize(image.size, Image.BILINEAR)
    heat = Image.fromarray(_jet(np.asarray(cam_img, dtype=np.float32) / 255.0), mode="RGB")
    return Image.blend(image, heat, alpha)
