"""ClinicalBERT-based encoder for pre-imaging referral notes."""

from __future__ import annotations

from typing import Sequence

from torch import Tensor, nn

from .base_context_encoder import BaseContextEncoder


class ClinicalBERTEncoder(BaseContextEncoder):
    """Encode pre-imaging clinical text using ``medicalai/ClinicalBERT``.

    Radiology impressions, post-scan notes, and diagnostic ground truth must
    never be passed to this encoder.
    """

    def __init__(
        self,
        embed_dim: int,
        model_name: str = "medicalai/ClinicalBERT",
        max_length: int = 256,
        local_files_only: bool = True,
    ) -> None:
        """Load the tokenizer/model and create a token projection."""
        super().__init__(embed_dim)
        if max_length < 1:
            raise ValueError("max_length must be positive.")
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install requirements.txt to use ClinicalBERT.") from error
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.projection = nn.Linear(int(self.model.config.hidden_size), embed_dim)
        self.max_length = max_length

    def forward(self, context_batch: Sequence[str]) -> Tensor:
        """Return projected pre-imaging note tokens."""
        if isinstance(context_batch, str):
            context_batch = [context_batch]
        if not all(isinstance(note, str) for note in context_batch):
            raise TypeError("ClinicalBERTEncoder accepts only note strings.")
        inputs = self.tokenizer(
            list(context_batch),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {name: value.to(device) for name, value in inputs.items()}
        encoded = self.model(**inputs).last_hidden_state
        projected = self.projection(encoded)
        return projected * inputs["attention_mask"].unsqueeze(-1).to(projected.dtype)
