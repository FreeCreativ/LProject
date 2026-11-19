"""Two-stage convolutional building block for 2D U-Net."""

from torch import Tensor, nn


class DoubleConv2D(nn.Module):
    """Apply two Conv2d-BatchNorm2d-GELU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Create the convolutional block."""
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError("Channel counts must be positive.")
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, image: Tensor) -> Tensor:
        """Transform a ``[B,C,H,W]`` feature map."""
        return self.layers(image)
