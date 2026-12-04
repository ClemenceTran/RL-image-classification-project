"""Transfer-learning classifier and safe checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .data import CLASS_NAMES


class SceneClassifier(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


def load_classifier(checkpoint_path: str | Path, device: torch.device | str = "cpu") -> SceneClassifier:
    """Load a saved model only when its class mapping matches this project."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if tuple(checkpoint["class_names"]) != CLASS_NAMES:
        raise ValueError("Checkpoint class names do not match the Intel scene label mapping.")
    model = SceneClassifier(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model
