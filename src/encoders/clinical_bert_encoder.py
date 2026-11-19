"""ClinicalBERT encoder for pre-imaging referral or clinical notes."""

from __future__ import annotations

from typing import List, Sequence

from torch import Tensor, nn

from .base_context_encoder import BaseContextEncoder


class ClinicalBERTEncoder(BaseContextEncoder):
    """Encode referral text with ClinicalBERT and project token embeddings.

    Only pre-imaging referral notes should be passed to this module. Diagnostic
    reports, image interpretations, and post-scan labels are not valid inputs.
    """

    def __init__(
        self,
        embed_dim: int,
        model_name: str = "medicalai/ClinicalBERT",
        max_length: int = 256,
        local_files_only: bool = False,
    ) -> None:
        """Load a ClinicalBERT tokenizer/model and create a projection layer."""
        super().__init__(embed_dim)
        if max_length < 1:
            raise ValueError("max_length must be positive.")
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install requirements.txt to use ClinicalBERTEncoder.") from error
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        hidden_size = int(self.model.config.hidden_size)
        self.projection = nn.Linear(hidden_size, embed_dim)
        self.max_length = max_length

    def forward(self, context_batch: Sequence[str]) -> Tensor:
        """Return projected token embeddings for pre-imaging note strings."""
        if isinstance(context_batch, str):
            context_batch = [context_batch]
        if not all(isinstance(note, str) for note in context_batch):
            raise TypeError("ClinicalBERTEncoder accepts only a batch of note strings.")
        tokenized = self.tokenizer(
            list(context_batch),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        tokenized = {key: value.to(device) for key, value in tokenized.items()}
        encoded = self.model(**tokenized).last_hidden_state
        projected = self.projection(encoded)
        # Zero padded positions so they do not carry spurious note content.
        return projected * tokenized["attention_mask"].unsqueeze(-1).to(projected.dtype)
