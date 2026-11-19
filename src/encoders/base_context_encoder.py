"""Abstract contract for pre-imaging clinical context encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from torch import Tensor, nn


class BaseContextEncoder(nn.Module, ABC):
    """Map allowed clinical inputs into a batch of context tokens."""

    def __init__(self, embed_dim: int) -> None:
        """Initialize the common output embedding dimension."""
        super().__init__()
        if embed_dim < 1:
            raise ValueError("embed_dim must be positive.")
        self.embed_dim = embed_dim

    @abstractmethod
    def forward(self, context_batch: Any) -> Tensor:
        """Return context embeddings shaped ``[B, SeqLen, embed_dim]``."""
