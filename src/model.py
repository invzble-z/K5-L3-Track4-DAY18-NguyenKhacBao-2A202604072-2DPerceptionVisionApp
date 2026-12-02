"""Model construction, transforms and a small predictor shared by train / evaluate / app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from src.config import CLASS_NAMES, FINAL_WEIGHTS_PATH

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(arch: str = "mobilenet_v3_small", pretrained: bool = True) -> nn.Module:
    n = len(CLASS_NAMES)
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return m


def train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    # No vertical flip / large rotation: they would change what "slouch" looks like.
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.RandomRotation(8),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def save_checkpoint(model: nn.Module, arch: str, img_size: int, path: Path = FINAL_WEIGHTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "img_size": img_size, "classes": list(CLASS_NAMES),
                "state_dict": model.state_dict()}, path)


class PosturePredictor:
    """Loads models/final.pt and returns {class: probability} for a BGR or RGB frame."""

    def __init__(self, weights: Path = FINAL_WEIGHTS_PATH, device: str = "cpu") -> None:
        ckpt = torch.load(weights, map_location=device, weights_only=True)
        if tuple(ckpt["classes"]) != CLASS_NAMES:
            raise ValueError(f"Checkpoint classes {ckpt['classes']} != {CLASS_NAMES}")
        self.model = build_model(ckpt["arch"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.tf = eval_transform(ckpt["img_size"])

    @torch.inference_mode()
    def predict_pil(self, img: Image.Image) -> dict[str, float]:
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        return {c: float(p) for c, p in zip(CLASS_NAMES, probs)}

    def predict_bgr(self, frame_bgr: np.ndarray) -> dict[str, float]:
        return self.predict_pil(Image.fromarray(frame_bgr[:, :, ::-1]))
