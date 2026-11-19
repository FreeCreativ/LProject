"""2D multi-class segmentation task head."""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_task import BaseTask


class SpineSegmentationTask(BaseTask):
    """Segment vertebral bodies, discs, and thecal sac in 2D."""

    def __init__(self, in_channels: int, num_classes: int = 13, dice_weight: float = 1.0) -> None:
        """Initialize a 1x1 segmentation head and class configuration."""
        super().__init__("segmentation", "segmentation")
        if in_channels < 1 or num_classes < 2 or dice_weight < 0:
            raise ValueError("Invalid segmentation task dimensions or dice_weight.")
        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.num_classes = num_classes
        self.dice_weight = dice_weight

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return per-pixel class logits ``[B,Classes,H,W]``."""
        return {"logits": self.classifier(shared_features["unet_decoded_map"])}

    def compute_loss(self, prediction: Dict[str, Tensor], target: Tensor) -> Tensor:
        """Combine masked cross-entropy and foreground soft Dice loss."""
        logits = prediction["logits"]
        valid = target != -100
        if not torch.any(valid):
            return logits.sum() * 0.0
        safe_target = target.masked_fill(~valid, 0)
        ce_map = F.cross_entropy(logits, safe_target, reduction="none")
        ce = self.masked_mean(ce_map, valid, logits)
        probabilities = logits.softmax(dim=1)
        one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2)
        mask = valid[:, None].to(probabilities.dtype)
        probabilities = probabilities * mask
        one_hot = one_hot.to(probabilities.dtype) * mask
        dimensions = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + one_hot.sum(dim=dimensions)
        present = one_hot.sum(dim=dimensions) > 0
        dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
        dice_loss = 1.0 - dice[present].mean() if torch.any(present) else logits.sum() * 0.0
        return ce + self.dice_weight * dice_loss

    def has_valid_targets(self, target: Tensor) -> bool:
        """Report whether any pixel is labeled."""
        return bool(torch.any(target != -100).item())
