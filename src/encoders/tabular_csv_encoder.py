"""MLP encoder for leakage-screened structured pre-imaging CSV inputs."""

from __future__ import annotations

from typing import Sequence

from torch import Tensor, nn

from .base_context_encoder import BaseContextEncoder


class TabularCSVEncoder(BaseContextEncoder):
    """Project numeric features from labels.csv into one context token.

    Feature names are checked against post-scan target terminology. Callers
    must provide only the dataset's pre-imaging feature tensor, never the full
    CSV row or target dictionary.
    """

    FORBIDDEN_TERMS = (
        "diagnos",
        "patholog",
        "morphology",
        "severity",
        "grade",
        "segmentation",
        "mask",
        "coordinate",
        "centroid",
        "zone",
        "herniation",
        "stenosis",
        "label",
        "target",
        "ground_truth",
        "groundtruth",
        "image",
        "scan",
        "mri",
        "report",
    )
    ALLOWED_PREFIXES = ("pre_imaging_", "clinical_", "referral_", "symptom_")
    ALLOWED_NAMES = {
        "age",
        "sex_female",
        "sex_male",
        "sex_other",
        "symptom_duration_days",
        "symptom_radicular",
    }

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        feature_names: Sequence[str],
        hidden_dim: int = 128,
    ) -> None:
        """Initialize the tabular projection after validating its schema."""
        super().__init__(embed_dim)
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if len(feature_names) != input_dim:
            raise ValueError("feature_names length must equal input_dim.")
        self._validate_feature_names(feature_names)
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    @classmethod
    def _validate_feature_names(cls, feature_names: Sequence[str]) -> None:
        """Reject known target fields and non-approved structured columns."""
        for name in feature_names:
            normalized = name.strip().lower()
            if any(term in normalized for term in cls.FORBIDDEN_TERMS):
                raise ValueError(f"Post-scan or image-derived feature is prohibited: {name}")
            is_allowed = normalized in cls.ALLOWED_NAMES or normalized.startswith(
                cls.ALLOWED_PREFIXES
            )
            if not is_allowed:
                raise ValueError(
                    f"Feature {name!r} is not on the pre-imaging context allowlist."
                )

    def forward(self, context_batch: Tensor) -> Tensor:
        """Return one projected context token per batch row."""
        if not isinstance(context_batch, Tensor):
            raise TypeError("TabularCSVEncoder accepts only a numeric tensor.")
        if context_batch.ndim != 2 or context_batch.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected tabular input [B, {self.input_dim}], got {tuple(context_batch.shape)}."
            )
        return self.network(context_batch.float()).unsqueeze(1)
