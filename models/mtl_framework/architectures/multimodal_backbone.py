"""Cross-attention fusion for image and clinical-context tokens."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..encoders import BaseContextEncoder
from .unet_2d_base import UNet2DBase


class MultimodalUNetBackbone(nn.Module):
    """Fuse injected clinical tokens with U-Net spatial features."""

    def __init__(
        self,
        unet: UNet2DBase,
        context_encoder: BaseContextEncoder,
        num_levels: int = 5,
        attention_heads: int = 4,
    ) -> None:
        """Register image and context encoders via dependency injection."""
        super().__init__()
        if num_levels < 1 or attention_heads < 1:
            raise ValueError("num_levels and attention_heads must be positive.")
        self.unet = unet
        self.context_encoder = context_encoder
        self.bottleneck_dim = unet.base_channels * 16
        if self.bottleneck_dim % attention_heads:
            raise ValueError("bottleneck dimension must be divisible by attention_heads.")
        self.cross_attention = nn.MultiheadAttention(
            self.bottleneck_dim,
            attention_heads,
            kdim=context_encoder.embed_dim,
            vdim=context_encoder.embed_dim,
            batch_first=True,
        )
        self.context_to_map = nn.Linear(self.bottleneck_dim, unet.base_channels)
        self.level_embeddings = nn.Parameter(
            torch.randn(num_levels, self.bottleneck_dim) * 0.02
        )

    def forward(self, image: Tensor, context_batch: Any) -> Dict[str, Tensor]:
        """Return decoded map, fused bottleneck, and five level embeddings."""
        bottleneck, decoded_map = self.unet(image)
        context = self.context_encoder(context_batch)
        if context.ndim != 3 or context.shape[0] != image.shape[0]:
            raise ValueError("Context encoder must return [B,SeqLen,embed_dim].")
        queries = bottleneck.flatten(2).transpose(1, 2)
        attended, _ = self.cross_attention(queries, context, context)
        fused = queries + attended
        batch, channels, height, width = bottleneck.shape
        fused_map = fused.transpose(1, 2).reshape(batch, channels, height, width)
        pooled = fused.mean(dim=1)
        context_map = self.context_to_map(pooled)[:, :, None, None]
        context_map = F.interpolate(
            context_map, size=decoded_map.shape[-2:], mode="bilinear", align_corners=False
        )
        levels = pooled[:, None, :] + self.level_embeddings[None, :, :]
        return {
            "unet_decoded_map": decoded_map + context_map,
            "unet_bottleneck": fused_map,
            "level_embeddings": levels,
        }
