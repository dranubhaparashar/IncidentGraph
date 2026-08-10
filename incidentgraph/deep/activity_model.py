from __future__ import annotations

import warnings

import torch
from torch import nn


class TinyVideoNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def build_activity_model(
    num_classes: int,
    backbone: str = "r3d_18",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    if backbone == "tiny3d":
        return TinyVideoNet(num_classes)
    if backbone != "r3d_18":
        raise ValueError(f"Unsupported backbone: {backbone}")
    from torchvision.models.video import R3D_18_Weights, r3d_18

    weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
    try:
        model = r3d_18(weights=weights)
    except Exception as exc:
        warnings.warn(f"Could not load pretrained R3D-18 weights ({exc}); using random initialization.")
        model = r3d_18(weights=None)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
