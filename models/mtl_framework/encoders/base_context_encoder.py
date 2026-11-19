"""Abstract contract for context encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from torch import Tensor, nn


class BaseContextEncoder(nn.Module, ABC):
    """Encode pre-imaging context into ``[B,SeqLen,embed_dim]`` tokens."""

    def __init__(self, embed_dim: int) -> None:
        """Initialize the output token dimension."""
        super().__init__()
        if embed_dim < 1:
            raise ValueError("embed_dim must be positive.")
        self.embed_dim = embed_dim

    @abstractmethod
    def forward(self, context_batch: Any) -> Tensor:
        """Convert a batch of safe context values to embeddings."""
