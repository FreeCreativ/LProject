"""Abstract task head contract with masked loss and uncertainty parameter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
from torch import Tensor, nn


class BaseHead(nn.Module, ABC):
    """Common behavior for prediction heads and missing-label-aware losses."""

    def __init__(self, task_name: str, target_key: str) -> None:
        """Initialize task identity and learnable homoscedastic uncertainty."""
        super().__init__()
        if not task_name or not target_key:
            raise ValueError("task_name and target_key must be non-empty.")
        self.task_name = task_name
        self.target_key = target_key
        self.log_var = nn.Parameter(torch.zeros(()))

    @abstractmethod
    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Predict this task from the backbone's shared feature dictionary."""

    @abstractmethod
    def compute_loss(self, prediction: Dict[str, Tensor], target: Any) -> Tensor:
        """Calculate this task's loss while ignoring missing labels."""

    @abstractmethod
    def has_valid_targets(self, target: Any) -> bool:
        """Return whether the current batch contains any supervised elements."""

    @staticmethod
    def masked_mean(losses: Tensor, valid: Tensor, reference: Tensor) -> Tensor:
        """Average valid loss entries, returning a differentiable zero if empty."""
        valid = valid.to(dtype=torch.bool, device=losses.device)
        if not torch.any(valid):
            return reference.sum() * 0.0
        return losses[valid].mean()
