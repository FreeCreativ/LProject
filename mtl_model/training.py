"""Train / validate one epoch for the lumbar MTL model.

Batch contract (from ``CompleteLumbarStudyDataset``):
    sag_x:            [B, 1, H, W]        float32
    sag_mask:         [B, C_sag, H, W]    float32 in {0,1}
    sag_class_valid:  [B, C_sag]          bool
    ax_stack_x:       [B, L, 1, H, W]     float32
    ax_masks:         [B, L, H, W]        float32 in {0,1}
    ax_mask_valid:    [B, L]              bool
    labels:           [B, L, T]           float32

Model returns ``(sag_seg, ax_seg, path_logits)``; seg tensors are ``None`` when
the corresponding head was disabled via ``segmentation``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

TARGET_NAMES = ("herniation", "lss", "bulge")


# ---------------------------------------------------------------------------
# Dice helpers
# ---------------------------------------------------------------------------
def _dice_per_channel_mean(pred_logits, target, valid):
    """Mean soft-Dice over channels where ``valid`` is True. Returns a float."""
    pred = torch.sigmoid(pred_logits)
    inter = (pred * target).sum(dim=(-2, -1))
    union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    dice = (2.0 * inter + 1e-6) / (union + 1e-6)
    v = valid.float()
    denom = v.sum()
    if denom.item() == 0:
        return None
    return float((dice * v).sum() / denom)


def _dice_loss_per_channel(pred_logits, target, valid):
    mean_dice = _dice_per_channel_mean(pred_logits, target, valid)
    if mean_dice is None:
        return None
    return 1.0 - mean_dice


def _composite_score(path_score, sag_dice, ax_dice):
    """Renormalised weighted score over the heads that actually ran."""
    parts = [(path_score, 0.4)]
    if sag_dice is not None:
        parts.append((sag_dice, 0.3))
    if ax_dice is not None:
        parts.append((ax_dice, 0.3))
    total_w = sum(w for _, w in parts)
    if total_w <= 0:
        return 0.0
    return sum(v * w for v, w in parts) / total_w


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, device, pos_weight=None):
    model.train()
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    running_loss = 0.0
    n_samples = 0
    skipped_sag = skipped_ax = 0

    for batch in loader:
        sag_x = batch["sag_x"].to(device, non_blocking=True)
        ax_x = batch["ax_stack_x"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        sag_m = batch["sag_mask"].to(device, non_blocking=True)
        sag_v = batch["sag_class_valid"].to(device, non_blocking=True)
        ax_m = batch["ax_masks"].to(device, non_blocking=True)
        ax_v = batch["ax_mask_valid"].to(device, non_blocking=True)

        sag_seg, ax_seg, path_logits = model(sag_x, ax_x)

        loss = bce(path_logits, labels)

        if sag_seg is not None:
            d = _dice_loss_per_channel(sag_seg, sag_m, sag_v)
            if d is not None:
                loss = loss + d
            else:
                skipped_sag += 1
        if ax_seg is not None:
            # ax_seg: [B, L, C_ax, H, W] — squeeze channel when C_ax == 1
            seg = ax_seg.squeeze(2) if ax_seg.shape[2] == 1 else ax_seg
            d = _dice_loss_per_channel(seg, ax_m, ax_v)
            if d is not None:
                loss = loss + d
            else:
                skipped_ax += 1

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = sag_x.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

    if skipped_sag or skipped_ax:
        print(
            f"  [train] batches with no valid sag mask: {skipped_sag}, "
            f"no valid ax mask: {skipped_ax}",
        )

    return running_loss / max(n_samples, 1)


# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate_epoch(model, loader, device):
    model.eval()
    bce = nn.BCEWithLogitsLoss()

    path_loss_sum = 0.0
    n_samples = 0
    sag_dices: list[float] = []
    ax_dices: list[float] = []

    probs_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []

    for batch in loader:
        sag_x = batch["sag_x"].to(device, non_blocking=True)
        ax_x = batch["ax_stack_x"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        sag_m = batch["sag_mask"].to(device, non_blocking=True)
        sag_v = batch["sag_class_valid"].to(device, non_blocking=True)
        ax_m = batch["ax_masks"].to(device, non_blocking=True)
        ax_v = batch["ax_mask_valid"].to(device, non_blocking=True)

        sag_seg, ax_seg, path_logits = model(sag_x, ax_x)

        bs = sag_x.size(0)
        path_loss_sum += float(bce(path_logits, labels).item()) * bs
        n_samples += bs

        probs_all.append(torch.sigmoid(path_logits).cpu())
        targets_all.append(labels.cpu())

        if sag_seg is not None:
            d = _dice_per_channel_mean(sag_seg, sag_m, sag_v)
            if d is not None:
                sag_dices.append(d)
        if ax_seg is not None:
            seg = ax_seg.squeeze(2) if ax_seg.shape[2] == 1 else ax_seg
            d = _dice_per_channel_mean(seg, ax_m, ax_v)
            if d is not None:
                ax_dices.append(d)

    mean_path_bce = path_loss_sum / max(n_samples, 1)
    sag_dice = sum(sag_dices) / len(sag_dices) if sag_dices else None
    ax_dice = sum(ax_dices) / len(ax_dices) if ax_dices else None

    # Per-target BCE + positive rate
    probs = torch.cat(probs_all, dim=0) if probs_all else torch.zeros(0)
    tgt = torch.cat(targets_all, dim=0) if targets_all else torch.zeros(0)

    pathology: dict[str, dict[str, float]] = {}
    if probs.numel():
        for t_idx, t_name in enumerate(TARGET_NAMES):
            p = probs[..., t_idx].clamp(1e-6, 1 - 1e-6).reshape(-1)
            y = tgt[..., t_idx].reshape(-1)
            pathology[t_name] = {
                "pos_rate": float(y.mean().item()),
                "bce": float(nn.functional.binary_cross_entropy(p, y).item()),
            }
    else:
        for t_name in TARGET_NAMES:
            pathology[t_name] = {"pos_rate": 0.0, "bce": float("nan")}

    path_score = 1.0 - mean_path_bce
    composite = _composite_score(path_score, sag_dice, ax_dice)

    return {
        "sag_dice": sag_dice,
        "ax_dice": ax_dice,
        "pathology": pathology,
        "path_bce": mean_path_bce,
        "composite_score": composite,
    }
