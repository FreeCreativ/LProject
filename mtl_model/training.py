import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score


def compute_multiclass_dice(preds, targets, num_classes):
    """Computes per-class Dice score excluding background (class 0)."""
    pred_classes = torch.argmax(preds, dim=1)
    dices = []
    for c in range(1, num_classes):
        pred_c = (pred_classes == c).float()
        targ_c = (targets == c).float()
        inter = (pred_c * targ_c).sum()
        denom = pred_c.sum() + targ_c.sum()
        dices.append(((2.0 * inter + 1e-6) / (denom + 1e-6)).item())
    return dices  # List of Dice scores for classes 1..num_classes-1


def train_one_epoch(model, loader, optimizer, device, cls_weight=0.5):
    model.train()
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    bce = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    for sag_img, ax_stack, sag_mask, ax_masks, labels in loader:
        sag_img, ax_stack = sag_img.to(device), ax_stack.to(device)
        sag_mask, ax_masks, labels = sag_mask.to(device), ax_masks.to(
            device,
        ), labels.to(device)

        optimizer.zero_grad()
        pred_sag, pred_ax, pred_path = model(sag_img, ax_stack)

        loss_sag = 0.5 * ce(pred_sag, sag_mask) + 0.5 * dice(pred_sag, sag_mask)
        loss_ax = (
            sum(
                0.5 * ce(pred_ax[:, lvl], ax_masks[:, lvl]) + 0.5 * dice(
                    pred_ax[:, lvl],
                    ax_masks[:, lvl],
                )
                    for lvl in range(3)
            ) / 3.0
        )
        loss_path = bce(pred_path, labels)

        loss = loss_sag + loss_ax + (cls_weight * loss_path)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_one_epoch(model, loader, optimizer, device, pos_weight=None, cls_weight=0.5):
    model.train()
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    bce = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight,
    )  # Automatically balances rare disorders

    total_loss = 0.0
    for sag_img, ax_stack, sag_mask, ax_masks, labels in loader:
        sag_img, ax_stack = sag_img.to(device), ax_stack.to(device)
        sag_mask, ax_masks, labels = sag_mask.to(device), ax_masks.to(
            device,
        ), labels.to(device)

        optimizer.zero_grad()
        pred_sag, pred_ax, pred_path = model(sag_img, ax_stack)

        loss_sag = 0.5 * ce(pred_sag, sag_mask) + 0.5 * dice(pred_sag, sag_mask)
        loss_ax = (
            sum(
                0.5 * ce(pred_ax[:, lvl], ax_masks[:, lvl]) + 0.5 * dice(
                    pred_ax[:, lvl],
                    ax_masks[:, lvl],
                )
                    for lvl in range(3)
            ) / 3.0
        )
        loss_path = bce(pred_path, labels)

        loss = loss_sag + loss_ax + (cls_weight * loss_path)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate_epoch(model, loader, device, threshold=0.5):
    model.eval()
    sag_dices_all, ax_dices_all = [], []
    all_probs, all_targets = [], []

    for sag_img, ax_stack, sag_mask, ax_masks, labels in loader:
        sag_img, ax_stack = sag_img.to(device), ax_stack.to(device)
        sag_mask, ax_masks = sag_mask.to(device), ax_masks.to(device)

        pred_sag, pred_ax, pred_path = model(sag_img, ax_stack)

        # 1. Sagittal Dice: [L3-L4, L4-L5, L5-S1]
        sag_dices_all.append(compute_multiclass_dice(pred_sag, sag_mask, num_classes=4))

        # 2. Axial Dice averaged across all 3 levels: [Disc, Spinal Canal]
        lvl_ax_dices = [
            compute_multiclass_dice(pred_ax[:, lvl], ax_masks[:, lvl], num_classes=3)
            for lvl in range(3)]
        ax_dices_all.append(np.mean(lvl_ax_dices, axis=0))

        # 3. Collect Pathology Predictions & Ground Truth [N, 3 levels, 3 disorders]
        probs = torch.sigmoid(pred_path).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())

    mean_sag_dice = np.mean(sag_dices_all, axis=0)  # [L3-L4, L4-L5, L5-S1]
    mean_ax_dice = np.mean(ax_dices_all, axis=0)  # [Disc, Spinal Canal]

    y_prob = np.concatenate(all_probs, axis=0).reshape(
        -1,
        3,
    )  # Flatten levels -> [N*3, 3 disorders]
    y_true = np.concatenate(all_targets, axis=0).reshape(-1, 3)
    y_pred = (y_prob >= threshold).astype(int)
    disorders = ["Herniation", "LSS", "Bulge"]
    cls_metrics = {}
    for j, name in enumerate(disorders):
        # Guard against validation splits missing a positive class
        auroc = roc_auc_score(y_true[:, j], y_prob[:, j]) if len(
            np.unique(y_true[:, j]),
        ) > 1 else float("nan")
        f1 = f1_score(y_true[:, j], y_pred[:, j], zero_division=0)
        cls_metrics[name] = {"AUROC": round(auroc, 3), "F1": round(f1, 3)}
    return {
        "sag_dice": {
            "L3-L4": round(mean_sag_dice[0], 3), "L4-L5": round(mean_sag_dice[1], 3),
            "L5-S1": round(mean_sag_dice[2], 3),
        },
        "ax_dice": {
            "Disc": round(mean_ax_dice[0], 3),
            "Canal": round(mean_ax_dice[1], 3),
        },
        "pathology": cls_metrics,
        "composite_score": float(
            np.mean(mean_sag_dice) + np.mean(mean_ax_dice) + np.nanmean(
                [m["AUROC"] for m in cls_metrics.values()],
            ),
        ),
    }
