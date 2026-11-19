"""Per-level disc detection, morphology classification, and axial zones."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_task import BaseTask


class DiscPathologyClassificationTask(BaseTask):
    """Classify normal/bulge/herniation and per-level axial zone labels."""

    def __init__(
        self,
        embedding_dim: int,
        num_levels: int = 5,
        num_morphology_classes: int = 5,
        num_zones: int = 6,
        focal_gamma: float = 0.0,
    ) -> None:
        """Create independent morphology, detection, and zone heads."""
        super().__init__("pathology", "pathology")
        if min(embedding_dim, num_levels, num_morphology_classes, num_zones) < 1:
            raise ValueError("All dimensions must be positive.")
        if focal_gamma < 0:
            raise ValueError("focal_gamma cannot be negative.")
        self.morphology_head = nn.Linear(embedding_dim, num_morphology_classes)
        self.detection_head = nn.Linear(embedding_dim, 1)
        self.zone_head = nn.Linear(embedding_dim, num_zones)
        self.focal_gamma = focal_gamma

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return per-level detection, morphology, and zone logits."""
        levels = shared_features["level_embeddings"]
        return {
            "detection_logits": self.detection_head(levels).squeeze(-1),
            "morphology_logits": self.morphology_head(levels),
            "zone_logits": self.zone_head(levels),
        }

    def compute_loss(
        self, prediction: Dict[str, Tensor], target: Dict[str, Tensor]
    ) -> Tensor:
        """Combine masked binary detection, morphology, and zone losses."""
        morphology_target = target["morphology"]
        valid_morphology = morphology_target != -100
        safe_morphology = morphology_target.masked_fill(~valid_morphology, 0)
        morphology_logits = prediction["morphology_logits"]
        ce = F.cross_entropy(
            morphology_logits.reshape(-1, morphology_logits.shape[-1]),
            safe_morphology.reshape(-1),
            reduction="none",
        ).reshape_as(morphology_target)
        if self.focal_gamma:
            selected_probability = morphology_logits.softmax(-1).gather(
                -1, safe_morphology.unsqueeze(-1)
            ).squeeze(-1)
            ce = ce * (1 - selected_probability).pow(self.focal_gamma)
        morphology_loss = self.masked_mean(ce, valid_morphology, morphology_logits)

        detection_target = target["detection"]
        detection_valid = detection_target != -100
        safe_detection = detection_target.masked_fill(~detection_valid, 0).float()
        detection_loss = F.binary_cross_entropy_with_logits(
            prediction["detection_logits"], safe_detection, reduction="none"
        )
        detection_loss = self.masked_mean(
            detection_loss, detection_valid, prediction["detection_logits"]
        )
        zone_target = target["zones"]
        zone_valid = torch.isfinite(zone_target)
        zone_loss = F.binary_cross_entropy_with_logits(
            prediction["zone_logits"],
            torch.nan_to_num(zone_target, nan=0.0),
            reduction="none",
        )
        zone_loss = self.masked_mean(zone_loss, zone_valid, prediction["zone_logits"])
        return morphology_loss + detection_loss + zone_loss

    def has_valid_targets(self, target: Any) -> bool:
        """Check morphology, detection, or zone annotations."""
        morphology = torch.any(target["morphology"] != -100)
        detection = torch.any(target["detection"] != -100)
        zones = torch.isfinite(target["zones"]).any()
        return bool((morphology | detection | zones).item())
