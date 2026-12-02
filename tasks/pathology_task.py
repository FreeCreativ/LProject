"""Disc morphology and axial-zone multi-task classification head."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_task import BaseTask


class DiscPathologyClassificationTask(BaseTask):
    """Predict per-level morphology classes and multi-label axial zones."""

    def __init__(
        self,
        embedding_dim: int,
        num_levels: int = 5,
        num_morphology_classes: int = 5,
        num_zones: int = 6,
        focal_gamma: float = 0.0,
    ) -> None:
        """Initialize per-level morphology and zone prediction layers."""
        super().__init__("pathology", "pathology")
        if min(embedding_dim, num_levels, num_morphology_classes, num_zones) < 1:
            raise ValueError("All dimensions must be positive.")
        if focal_gamma < 0:
            raise ValueError("focal_gamma cannot be negative.")
        self.morphology_head = nn.Linear(embedding_dim, num_morphology_classes)
        self.zone_head = nn.Linear(embedding_dim, num_zones)
        self.num_levels = num_levels
        self.focal_gamma = focal_gamma

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return morphology logits and per-zone binary logits per disc level."""
        levels = shared_features["level_embeddings"]
        return {
            "morphology_logits": self.morphology_head(levels),
            "zone_logits": self.zone_head(levels),
        }

    def compute_loss(self, prediction: Dict[str, Tensor], target: Dict[str, Tensor]) -> Tensor:
        """Combine masked morphology focal/CE loss and axial-zone BCE."""
        logits = prediction["morphology_logits"]
        morphology_target = target["morphology"]
        valid_morphology = morphology_target != -100
        safe_target = morphology_target.masked_fill(~valid_morphology, 0)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            safe_target.reshape(-1),
            reduction="none",
        ).reshape_as(morphology_target)
        if self.focal_gamma:
            probabilities = logits.softmax(dim=-1)
            selected = probabilities.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
            ce = (1.0 - selected).pow(self.focal_gamma) * ce
        morphology_loss = self.masked_mean(ce, valid_morphology, logits)
        zone_target = target["zones"]
        zone_loss = self.compute_zone_loss(prediction, zone_target)
        return morphology_loss + zone_loss

    def compute_zone_loss(self, prediction: Dict[str, Tensor], target: Tensor) -> Tensor:
        """Compute masked BCE for optional multi-label axial zone targets."""
        logits = prediction["zone_logits"]
        valid = torch.isfinite(target)
        safe_target = torch.nan_to_num(target, nan=0.0)
        losses = F.binary_cross_entropy_with_logits(logits, safe_target, reduction="none")
        return self.masked_mean(losses, valid, logits)

    def has_valid_targets(self, target: Any) -> bool:
        """Report whether morphology or zone supervision exists in the batch."""
        morphology_valid = torch.any(target["morphology"] != -100)
        zone_valid = torch.isfinite(target["zones"]).any()
        return bool((morphology_valid | zone_valid).item())
