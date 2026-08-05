from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED = ("resnet18", "resnet50", "efficientnet_b0")


def build_model(
    arch: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    if arch not in SUPPORTED:
        raise ValueError(f"arch must be one of {SUPPORTED}, got {arch!r}")

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        in_f = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
        in_f = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    else:  
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_f = net.classifier[1].in_features
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))

    if freeze_backbone:
        head = head_parameters(net, arch)
        head_ids = {id(p) for p in head}
        for p in net.parameters():
            if id(p) not in head_ids:
                p.requires_grad_(False)

    net.arch = arch  
    return net


def head_parameters(net: nn.Module, arch: str) -> list[nn.Parameter]:
    module = net.fc if arch.startswith("resnet") else net.classifier
    return list(module.parameters())


def param_groups(net: nn.Module, arch: str, lr: float, backbone_lr_mult: float) -> list[dict]:
    head = head_parameters(net, arch)
    head_ids = {id(p) for p in head}
    backbone = [p for p in net.parameters() if id(p) not in head_ids and p.requires_grad]
    groups = [{"params": head, "lr": lr}]
    if backbone:
        groups.append({"params": backbone, "lr": lr * backbone_lr_mult})
    return groups


def gradcam_target_layer(net: nn.Module, arch: str | None = None) -> nn.Module:
    arch = arch or getattr(net, "arch", "resnet18")
    if arch.startswith("resnet"):
        return net.layer4[-1]
    if arch == "efficientnet_b0":
        return net.features[-1]
    raise ValueError(f"No Grad-CAM target layer defined for {arch!r}")


def load_checkpoint(path, map_location="cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    net = build_model(
        arch=ckpt.get("arch", "resnet18"),
        num_classes=len(ckpt.get("class_names", ["fake", "real"])),
        pretrained=False,
        dropout=ckpt.get("dropout", 0.2),
    )
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    return net, ckpt
