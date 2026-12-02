"""Multi-task model with dynamically registered task heads."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from torch import Tensor, nn

from ..tasks import BaseTask
from .multimodal_backbone import MultimodalUNetBackbone


class MultimodalMTLModel(nn.Module):
    """Route shared features to task heads and aggregate active task losses."""

    def __init__(self, backbone: MultimodalUNetBackbone, tasks: List[BaseTask]) -> None:
        """Register a multimodal backbone and uniquely named tasks."""
        super().__init__()
        if not tasks:
            raise ValueError("At least one task is required.")
        names = [task.task_name for task in tasks]
        if len(names) != len(set(names)):
            raise ValueError("Task names must be unique.")
        self.backbone = backbone
        self.tasks = nn.ModuleDict({task.task_name: task for task in tasks})

    def forward(
        self,
        image: Tensor,
        context_batch: Any,
        targets: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run shared feature extraction and optionally calculate task losses."""
        shared_features = self.backbone(image, context_batch)
        predictions = {
            name: task(shared_features) for name, task in self.tasks.items()
        }
        result: Dict[str, Any] = {
            "predictions": predictions,
            "shared_features": shared_features,
        }
        if targets is None:
            return result

        task_losses: Dict[str, Tensor] = {}
        weighted_losses: List[Tensor] = []
        for name, task in self.tasks.items():
            target = targets.get(task.target_key)
            if target is None:
                continue
            loss = task.compute_loss(predictions[name], target)
            task_losses[name] = loss
            if task.has_valid_targets(target):
                weighted_losses.append((-task.log_var).exp() * loss + task.log_var)
        result["task_losses"] = task_losses
        if weighted_losses:
            result["loss"] = sum(weighted_losses) / len(weighted_losses)
        else:
            first_prediction = next(iter(predictions.values()))
            reference = next(iter(first_prediction.values()))
            result["loss"] = reference.sum() * 0.0
        return result
