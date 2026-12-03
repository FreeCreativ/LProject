"""Variable-view MRI encoders with separate sagittal and axial pathology heads."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import Tensor, nn
from monai.networks.nets import UNet

from LumbarMTLModel.heads import LumbarPathologyPresenceHead

MODEL_ARCHITECTURE_VERSION = "monai-1.6.2"


class DynamicViewPathologyModel(nn.Module):
    """Route variable sagittal/axial inputs to view-specific CNNs and heads."""

    def __init__(self, base_channels: int = 8) -> None:
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive.")
        embedding_dim = base_channels * 16
        channels = tuple(base_channels * (2**index) for index in range(5))
        self.encoders = nn.ModuleDict(
            {
                view: UNet(
                    spatial_dims=2,
                    in_channels=1,
                    out_channels=embedding_dim,
                    channels=channels,
                    strides=(2, 2, 2, 2),
                    num_res_units=2,
                    norm="INSTANCE",
                )
                for view in ("sagittal", "axial")
            }
        )
        self.embedding_dim = embedding_dim
        self.architecture_version = MODEL_ARCHITECTURE_VERSION
        self.pathology_task = LumbarPathologyPresenceHead(embedding_dim)

    def forward(
        self,
        views: Dict[str, Tensor],
        view_masks: Dict[str, Tensor],
        targets: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Any]:
        """Return per-view and fused pathology logits, with optional masked loss."""
        features: Dict[str, Tensor] = {}
        view_presence = []
        for view in ("sagittal", "axial"):
            images = views[view]
            mask = view_masks[view]
            if images.ndim != 5 or images.shape[2] != 1:
                raise ValueError(
                    f"{view} images must have shape [B,N,1,H,W], "
                    f"got {tuple(images.shape)}"
                )
            if any(dimension % 16 for dimension in images.shape[-2:]):
                raise ValueError(
                    "MONAI U-Net image height and width must be divisible by 16, "
                    f"got {tuple(images.shape[-2:])}."
                )
            if mask.shape != images.shape[:2]:
                raise ValueError(
                    f"{view} mask shape {tuple(mask.shape)} does not match "
                    f"images {tuple(images.shape[:2])}"
                )
            present = mask.any(dim=1)
            view_presence.append(present)
            features[f"{view}_present"] = present
            if torch.any(present):
                batch_size, count = images.shape[:2]
                flattened = images.reshape(batch_size * count, *images.shape[2:])
                encoded_map = self.encoders[view](flattened)
                encoded = encoded_map.mean(dim=(-2, -1)).reshape(
                    batch_size, count, -1
                )
                weights = mask.to(dtype=encoded.dtype).unsqueeze(-1)
                embedding = (encoded * weights).sum(dim=1) / weights.sum(
                    dim=1
                ).clamp_min(1.0)
            else:
                embedding = images.new_zeros((images.shape[0], self.embedding_dim))
            features[f"{view}_embedding"] = embedding

        view_presence_tensor = torch.stack(view_presence, dim=1)
        if torch.any(~view_presence_tensor.any(dim=1)):
            raise ValueError("Every case must include at least one sagittal or axial image.")
        prediction = self.pathology_task(features)
        prediction["view_present"] = view_presence_tensor
        result: Dict[str, Any] = {
            "logits": prediction["logits"],
            "probabilities": prediction["logits"].sigmoid(),
            "view_logits": prediction["view_logits"],
            "view_present": view_presence_tensor,
        }

        if targets is not None:
            target = targets.get(self.pathology_task.target_key)
            if target is not None:
                result["loss"] = self.pathology_task.compute_loss(prediction, target)
        return result
