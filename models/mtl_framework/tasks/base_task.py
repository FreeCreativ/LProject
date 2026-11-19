"""Abstract task head with missing-label-aware loss contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import torch
from torch import Tensor, nn


class BaseTask(nn.Module, ABC):
    """Task head contract with learnable homoscedastic uncertainty."""

    def __init__(self, task_name: str, target_key: str) -> None:
        """Set a unique registration name and target mapping key."""
        super().__init__()
        if not task_name or not target_key:
            raise ValueError("task_name and target_key must be non-empty.")
        self.task_name = task_name
        self.target_key = target_key
        self.log_var = nn.Parameter(torch.zeros(()))

    @abstractmethod
    def forward(self, shared_features: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Generate this task's predictions from shared backbone features."""

    @abstractmethod
    def compute_loss(self, prediction: Dict[str, Tensor], target: Any) -> Tensor:
        """Compute this task's masked supervised loss."""

    @abstractmethod
    def has_valid_targets(self, target: Any) -> bool:
        """Return whether the batch contains at least one valid annotation."""

    @staticmethod
    def masked_mean(losses: Tensor, valid: Tensor, reference: Tensor) -> Tensor:
        """Average valid entries or return a differentiable zero."""
        valid = valid.to(device=losses.device, dtype=torch.bool)
        if not torch.any(valid):
            return reference.sum() * 0.0
        return losses[valid].mean()
