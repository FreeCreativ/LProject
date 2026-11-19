"""2D multi-class vertebral, disc, and thecal sac segmentation head."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_task import BaseTask


class SpineSegmentationTask(BaseTask):
    """Predict 13 pixel classes from the decoded 224x224 map."""

    def __init__(self, in_channels: int, num_classes: int = 13) -> None:
        """Initialize a 1x1 segmentation classifier."""
        super().__init__("segmentation", "segmentation")
        if in_channels < 1 or num_classes < 2:
            raise ValueError("Invalid segmentation dimensions.")
        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.num_classes = num_classes

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return pixel logits with shape ``[B,Classes,H,W]``."""
        return {"logits": self.classifier(shared_features["unet_decoded_map"])}

    def compute_loss(self, prediction: Dict[str, Tensor], target: Tensor) -> Tensor:
        """Combine masked cross-entropy and soft multiclass Dice losses."""
        logits = prediction["logits"]
        valid = target != -100
        if not torch.any(valid):
            return logits.sum() * 0.0
        safe_target = target.masked_fill(~valid, 0)
        ce = self.masked_mean(
            F.cross_entropy(logits, safe_target, reduction="none"), valid, logits
        )
        probabilities = logits.softmax(dim=1) * valid[:, None].to(logits.dtype)
        one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.to(logits.dtype) * valid[:, None].to(logits.dtype)
        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        denominator = probabilities.sum(dims) + one_hot.sum(dims)
        present = one_hot.sum(dims) > 0
        dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
        dice_loss = 1 - dice[present].mean() if torch.any(present) else logits.sum() * 0
        return ce + dice_loss

    def has_valid_targets(self, target: Tensor) -> bool:
        """Check whether at least one pixel has a segmentation annotation."""
        return bool(torch.any(target != -100).item())
