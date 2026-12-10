import numpy as np
import torch


def compute_pos_weights(train_studies, device, max_weight=10.0):
    """
    Computes a [3, 3] pos_weight tensor (negative_count / positive_count)
    from train_studies so rare pathologies get higher gradient weight.
    """
    # Stack all training labels -> shape [N_patients, 3 levels, 3 disorders]
    all_labels = np.stack([s["labels"] for s in train_studies], axis=0)

    pos_counts = all_labels.sum(axis=0)  # [3, 3]
    neg_counts = len(train_studies) - pos_counts

    # Avoid division by zero and clamp extreme weights for training stability
    weights = neg_counts / np.maximum(pos_counts, 1.0)
    weights = np.clip(weights, 1.0, max_weight)

    return torch.tensor(weights, dtype=torch.float32, device=device)
