"""2D U-Net encoder-decoder with reusable spatial features."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .double_conv_2d import DoubleConv2D


class UNet2DBase(nn.Module):
    """Encode a 2D image and return its bottleneck and decoded feature map."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        """Build a four-level U-Net encoder-decoder."""
        super().__init__()
        if in_channels < 1 or base_channels < 1:
            raise ValueError("in_channels and base_channels must be positive.")
        self.base_channels = base_channels
        self.enc1 = DoubleConv2D(in_channels, base_channels)
        self.enc2 = DoubleConv2D(base_channels, base_channels * 2)
        self.enc3 = DoubleConv2D(base_channels * 2, base_channels * 4)
        self.enc4 = DoubleConv2D(base_channels * 4, base_channels * 8)
        self.bottleneck = DoubleConv2D(base_channels * 8, base_channels * 16)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.up4 = DoubleConv2D(base_channels * 24, base_channels * 8)
        self.up3 = DoubleConv2D(base_channels * 12, base_channels * 4)
        self.up2 = DoubleConv2D(base_channels * 6, base_channels * 2)
        self.up1 = DoubleConv2D(base_channels * 3, base_channels)

    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor]:
        """Return ``(bottleneck, decoded_map)`` for ``image [B,C,H,W]``."""
        if image.ndim != 4:
            raise ValueError(f"Expected image [B,C,H,W], got {tuple(image.shape)}.")
        enc1 = self.enc1(image)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        bottleneck = self.bottleneck(self.pool(enc4))

        decoded = self._decode(bottleneck, enc4, self.up4)
        decoded = self._decode(decoded, enc3, self.up3)
        decoded = self._decode(decoded, enc2, self.up2)
        decoded = self._decode(decoded, enc1, self.up1)
        return bottleneck, decoded

    @staticmethod
    def _decode(lower: Tensor, skip: Tensor, block: DoubleConv2D) -> Tensor:
        """Upsample to a skip tensor's exact spatial shape and concatenate."""
        upsampled = F.interpolate(
            lower, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return block(torch.cat((skip, upsampled), dim=1))
