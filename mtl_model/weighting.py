"""Positive-class weights for the pathology BCE, derived from the training split.

Returns a [L, T] tensor broadcastable against ``path_logits: [B, L, T]`` when
passed to ``nn.BCEWithLogitsLoss(pos_weight=...)``.
"""

from __future__ import annotations

import torch

N_LEVELS  = 3
N_TARGETS = 3
MAX_WEIGHT = 20.0     # cap so a 1/12 class doesn't explode the loss


def compute_pos_weights(train_studies, device, max_weight: float = MAX_WEIGHT):
    pos = torch.zeros((N_LEVELS, N_TARGETS), dtype=torch.float32)
    n = len(train_studies)
    if n == 0:
        return torch.ones((N_LEVELS, N_TARGETS), dtype=torch.float32, device=device)

    for s in train_studies:
        labels = torch.as_tensor(s["labels"], dtype=torch.float32)
        pos += (labels > 0.5).float()

    neg = float(n) - pos
    w = neg / pos.clamp(min=1.0)
    w = w.clamp(max=max_weight)
    return w.to(device)