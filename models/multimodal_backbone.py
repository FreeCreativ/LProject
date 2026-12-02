"""Cross-attention fusion of 2D MRI features and clinical context."""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..encoders import BaseContextEncoder
from .unet_2d_base import UNet2DBase


class MultimodalUNetBackbone(nn.Module):
    """Fuse U-Net bottleneck tokens with an injected clinical encoder."""

    def __init__(
        self,
        unet: UNet2DBase,
        context_encoder: BaseContextEncoder,
        num_levels: int = 5,
        attention_heads: int = 4,
    ) -> None:
        """Inject the imaging model and pre-imaging context encoder."""
        super().__init__()
        if num_levels < 1 or attention_heads < 1:
            raise ValueError("num_levels and attention_heads must be positive.")
        self.unet = unet
        self.context_encoder = context_encoder
        bottleneck_dim = unet.base_channels * 16
        if bottleneck_dim % attention_heads != 0:
            raise ValueError("The U-Net bottleneck dimension must divide attention_heads.")
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=bottleneck_dim,
            num_heads=attention_heads,
            kdim=context_encoder.embed_dim,
            vdim=context_encoder.embed_dim,
            batch_first=True,
        )
        self.context_to_map = nn.Linear(bottleneck_dim, unet.base_channels)
        self.level_embeddings = nn.Parameter(torch.randn(num_levels, bottleneck_dim) * 0.02)
        self.num_levels = num_levels

    def forward(self, image: Tensor, context_batch: Any) -> Dict[str, Tensor]:
        """Return the shared feature contract consumed by all task heads."""
        bottleneck, decoded_map = self.unet(image)
        context_tokens = self.context_encoder(context_batch)
        if context_tokens.ndim != 3:
            raise ValueError("Context encoder output must be [B, SeqLen, embed_dim].")
        if context_tokens.shape[0] != image.shape[0]:
            raise ValueError("Image and context batch sizes must match.")

        batch, channels, height, width = bottleneck.shape
        queries = bottleneck.flatten(2).transpose(1, 2)
        attended, _ = self.cross_attention(queries, context_tokens, context_tokens)
        fused_tokens = queries + attended
        fused_bottleneck = fused_tokens.transpose(1, 2).reshape(
            batch, channels, height, width
        )
        pooled_context = fused_tokens.mean(dim=1)
        context_map = self.context_to_map(pooled_context)[:, :, None, None]
        context_map = F.interpolate(
            context_map, size=decoded_map.shape[-2:], mode="bilinear", align_corners=False
        )
        levels = pooled_context[:, None, :] + self.level_embeddings[None, :, :]
        return {
            "unet_decoded_map": decoded_map + context_map,
            "unet_bottleneck": fused_bottleneck,
            "level_embeddings": levels,
        }
