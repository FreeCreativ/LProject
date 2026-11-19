"""Dynamic multi-task model with homoscedastic uncertainty aggregation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from torch import Tensor, nn

from ..tasks import BaseTask
from .multimodal_backbone import MultimodalUNetBackbone


class MultimodalMTLModel(nn.Module):
    """Route shared features to injected tasks and combine active losses."""

    def __init__(
        self, backbone: MultimodalUNetBackbone, tasks: List[BaseTask]
    ) -> None:
        """Register a backbone and uniquely named tasks."""
        super().__init__()
        if not tasks:
            raise ValueError("At least one task is required.")
        names = [task.task_name for task in tasks]
        if len(set(names)) != len(names):
            raise ValueError("Task names must be unique.")
        self.backbone = backbone
        self.tasks = nn.ModuleDict({task.task_name: task for task in tasks})

    def forward(
        self,
        image: Tensor,
        context_batch: Any,
        targets: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return task predictions and, when targets are given, total loss."""
        shared = self.backbone(image, context_batch)
        predictions = {
            name: task(shared) for name, task in self.tasks.items()
        }
        result: Dict[str, Any] = {
            "shared_features": shared,
            "predictions": predictions,
        }
        if targets is None:
            return result
        task_losses: Dict[str, Tensor] = {}
        weighted: List[Tensor] = []
        for name, task in self.tasks.items():
            target = targets.get(task.target_key)
            if target is None:
                continue
            loss = task.compute_loss(predictions[name], target)
            task_losses[name] = loss
            if task.has_valid_targets(target):
                weighted.append((-task.log_var).exp() * loss + task.log_var)
        result["task_losses"] = task_losses
        if weighted:
            result["loss"] = sum(weighted) / len(weighted)
        else:
            first = next(iter(predictions.values()))
            result["loss"] = next(iter(first.values())).sum() * 0.0
        return result
