"""2D U-Net encoder-decoder producing shared spatial maps."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .double_conv_2d import DoubleConv2D


class UNet2DBase(nn.Module):
    """Encode and decode 224x224 slices before applying task heads."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        """Create a four-level 2D U-Net."""
        super().__init__()
        if in_channels < 1 or base_channels < 1:
            raise ValueError("in_channels and base_channels must be positive.")
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.enc1 = DoubleConv2D(in_channels, base_channels)
        self.enc2 = DoubleConv2D(base_channels, base_channels * 2)
        self.enc3 = DoubleConv2D(base_channels * 2, base_channels * 4)
        self.enc4 = DoubleConv2D(base_channels * 4, base_channels * 8)
        self.bottleneck = DoubleConv2D(base_channels * 8, base_channels * 16)
        self.pool = nn.MaxPool2d(2)
        self.dec4 = DoubleConv2D(base_channels * 24, base_channels * 8)
        self.dec3 = DoubleConv2D(base_channels * 12, base_channels * 4)
        self.dec2 = DoubleConv2D(base_channels * 6, base_channels * 2)
        self.dec1 = DoubleConv2D(base_channels * 3, base_channels)

    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor]:
        """Return bottleneck and decoded map for ``image [B,3,224,224]``."""
        if image.ndim != 4 or image.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected [B,{self.in_channels},H,W], got {tuple(image.shape)}."
            )
        e1 = self.enc1(image)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bottleneck = self.bottleneck(self.pool(e4))
        decoded = self._decode(bottleneck, e4, self.dec4)
        decoded = self._decode(decoded, e3, self.dec3)
        decoded = self._decode(decoded, e2, self.dec2)
        decoded = self._decode(decoded, e1, self.dec1)
        return bottleneck, decoded

    @staticmethod
    def _decode(lower: Tensor, skip: Tensor, block: DoubleConv2D) -> Tensor:
        """Upsample to the skip shape, concatenate, and refine features."""
        upsampled = F.interpolate(
            lower, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return block(torch.cat((skip, upsampled), dim=1))
