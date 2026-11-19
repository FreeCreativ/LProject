"""Leakage-guarded encoder for structured pre-imaging CSV features."""

from __future__ import annotations

from typing import Sequence

from torch import Tensor, nn

from .base_context_encoder import BaseContextEncoder


class TabularCSVEncoder(BaseContextEncoder):
    """Project allowlisted numeric context into one token per patient."""

    ALLOWED_FEATURES = {
        "age",
        "symptom_duration_days",
        "sex_female",
        "sex_male",
        "sex_other",
        "symptom_radicular",
    }

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        feature_names: Sequence[str],
        hidden_dim: int = 128,
    ) -> None:
        """Validate feature provenance and initialize an MLP projection."""
        super().__init__(embed_dim)
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if len(feature_names) != input_dim:
            raise ValueError("feature_names must match input_dim.")
        unknown = set(feature_names).difference(self.ALLOWED_FEATURES)
        if unknown:
            raise ValueError(f"Non-allowlisted context features are prohibited: {sorted(unknown)}")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, context_batch: Tensor) -> Tensor:
        """Return ``[B,1,embed_dim]`` clinical tokens."""
        if not isinstance(context_batch, Tensor):
            raise TypeError("TabularCSVEncoder expects a tensor.")
        if context_batch.ndim != 2 or context_batch.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected [B,{self.input_dim}] tabular features, got {tuple(context_batch.shape)}."
            )
        return self.network(context_batch.float()).unsqueeze(1)
