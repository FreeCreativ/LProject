"""Disc-level normalized coordinate regression task."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_task import BaseTask


class DiscLevelLocalizationTask(BaseTask):
    """Predict five sagittal ``(y,x)`` disc centroids."""

    def __init__(self, embedding_dim: int, num_levels: int = 5) -> None:
        """Initialize a per-level coordinate regressor."""
        super().__init__("localization", "coordinates")
        if embedding_dim < 1 or num_levels < 1:
            raise ValueError("embedding_dim and num_levels must be positive.")
        self.regressor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, 2),
            nn.Sigmoid(),
        )

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return normalized ``[B,5,2]`` coordinate predictions."""
        return {"coordinates": self.regressor(shared_features["level_embeddings"])}

    def compute_loss(self, prediction: Dict[str, Tensor], target: Tensor) -> Tensor:
        """Calculate Smooth L1 only for fully annotated coordinate pairs."""
        predicted = prediction["coordinates"]
        valid = torch.isfinite(target).all(dim=-1)
        safe_target = torch.nan_to_num(target, nan=0.0)
        losses = F.smooth_l1_loss(predicted, safe_target, reduction="none").mean(-1)
        return self.masked_mean(losses, valid, predicted)

    def has_valid_targets(self, target: Tensor) -> bool:
        """Check for any finite ``(y,x)`` pair."""
        return bool(torch.isfinite(target).all(dim=-1).any().item())
