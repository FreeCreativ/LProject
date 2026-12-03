"""Per-disc multi-label lumbar pathology presence heads."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base_head import BaseHead


class LumbarPathologyPresenceHead(BaseHead):
    """Predict stenosis, disc bulge, and herniation from routed view features."""

    LABELS = ("lumbar_spinal_stenosis", "disc_bulge", "herniation")

    def __init__(self, embedding_dim: int) -> None:
        super().__init__("pathology_presence", "pathology_presence")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        self.view_heads = nn.ModuleDict(
            {
                "sagittal": nn.Linear(embedding_dim, len(self.LABELS)),
                "axial": nn.Linear(embedding_dim, len(self.LABELS)),
            }
        )

    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Any]:
        view_logits = {
            view: self.view_heads[view](shared_features[f"{view}_embedding"])
            for view in self.view_heads
        }
        view_presence = torch.stack(
            [shared_features[f"{view}_present"] for view in self.view_heads], dim=1
        )
        logits = torch.stack(list(view_logits.values()), dim=1)
        weights = view_presence.to(dtype=logits.dtype).unsqueeze(-1)
        if torch.any(weights.sum(dim=1) == 0):
            raise ValueError("Every case must contain at least one supported MRI view.")
        fused_logits = (logits * weights).sum(dim=1) / weights.sum(dim=1)
        return {"logits": fused_logits, "view_logits": view_logits}

    def compute_loss(
        self, prediction: Dict[str, Any], target: Tensor
    ) -> Tensor:
        logits = prediction["logits"]
        if target.shape != logits.shape:
            raise ValueError(
                f"Expected pathology targets {tuple(logits.shape)}, "
                f"got {tuple(target.shape)}."
            )
        valid = torch.isfinite(target)
        safe_target = torch.nan_to_num(target, nan=0.0)
        fused_loss = F.binary_cross_entropy_with_logits(
            logits, safe_target, reduction="none"
        )
        total_loss = self.masked_mean(fused_loss, valid, logits)

        auxiliary_losses = []
        for view_index, view in enumerate(self.view_heads):
            present = prediction["view_present"][:, view_index].unsqueeze(-1)
            view_valid = valid & present
            view_loss = F.binary_cross_entropy_with_logits(
                prediction["view_logits"][view], safe_target, reduction="none"
            )
            if torch.any(view_valid):
                auxiliary_losses.append(self.masked_mean(view_loss, view_valid, logits))
        if auxiliary_losses:
            total_loss = total_loss + torch.stack(auxiliary_losses).mean() * 0.5
        return total_loss

    def has_valid_targets(self, target: Any) -> bool:
        return bool(torch.isfinite(target).any().item())
