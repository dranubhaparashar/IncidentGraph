from __future__ import annotations

import warnings

import torch
from torch import nn
from torch.nn import functional as F


class VideoReIDNet(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except Exception as exc:
            warnings.warn(f"Could not load pretrained ResNet-18 weights ({exc}); using random initialization.")
            backbone = resnet18(weights=None)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(nn.Linear(feature_dim, embedding_dim), nn.BatchNorm1d(embedding_dim))
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, clip: torch.Tensor):
        batch, time, channels, height, width = clip.shape
        features = self.backbone(clip.reshape(batch * time, channels, height, width))
        features = features.reshape(batch, time, -1).mean(dim=1)
        embedding = F.normalize(self.projection(features), dim=1)
        logits = self.classifier(embedding)
        return embedding, logits


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    distances = torch.cdist(embeddings, embeddings, p=2)
    same = labels[:, None].eq(labels[None, :])
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = same & ~eye
    negative = ~same
    hardest_positive = torch.where(positive, distances, torch.zeros_like(distances)).max(dim=1).values
    hardest_negative = torch.where(negative, distances, torch.full_like(distances, float("inf"))).min(dim=1).values
    valid = positive.any(dim=1) & negative.any(dim=1)
    if not valid.any():
        return embeddings.sum() * 0.0
    return torch.relu(hardest_positive[valid] - hardest_negative[valid] + margin).mean()
