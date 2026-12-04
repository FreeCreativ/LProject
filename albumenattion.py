import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A

LEVEL_MAP = {"L3-L4": 0, "L4-L5": 1, "L5-S1": 2}


# ==============================================================================
# 1. PATIENT-LEVEL CSV PARSER & SPLITTER
# ==============================================================================
def build_patient_studies(csv_path, val_size=0.2, seed=42):
    df = pd.read_csv(csv_path)
    df["level_idx"] = df["level"].str.strip().str.upper().map(LEVEL_MAP)

    studies = []
    for pid, group in df.groupby("patient_id"):
        group = group.sort_values("level_idx")
        studies.append({
            "patient_id": pid,
            "sag_img": group["sag_img_path"].iloc[0],
            "sag_mask": group["sag_mask_path"].iloc[0],
            "ax_imgs": tuple(group["ax_img_path"].tolist()),      # (L3-L4, L4-L5, L5-S1)
            "ax_masks": tuple(group["ax_mask_path"].tolist()),   # (L3-L4, L4-L5, L5-S1)
            "labels": group[["herniation", "lss", "bulge"]].values.astype(np.float32),  # [3, 3]
        })

    return train_test_split(studies, test_size=val_size, random_state=seed)


# ==============================================================================
# 2. SYNCHRONIZED AUGMENTATION PIPELINES
# ==============================================================================
def get_transforms(is_train=True):
    if not is_train:
        return None, None

    # Sagittal: NO vertical/horizontal flips (preserves anterior/posterior & L3->S1 order)
    sag_transform = A.Compose([
        A.Affine(scale=(0.92, 1.08), translate_percent=(-0.04, 0.04), rotate=(-7, 7), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
    ])

    # Axial: Horizontal flip IS anatomically valid (left/right symmetry) + shared across all 3 levels
    ax_transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.92, 1.08), translate_percent=(-0.04, 0.04), rotate=(-10, 10), p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        ],
        additional_targets={
            "image1": "image", "image2": "image",
            "mask1": "mask", "mask2": "mask",
        },
    )
    return sag_transform, ax_transform


# ==============================================================================
# 3. PILLOW PATIENT STUDY DATASET WITH AUGMENTATIONS
# ==============================================================================
class CompleteLumbarStudyDataset(Dataset):
    def __init__(self, studies, img_size=(256, 256), is_train=True):
        self.studies = studies
        self.img_size = img_size
        self.sag_tf, self.ax_tf = get_transforms(is_train=is_train)

    def __len__(self):
        return len(self.studies)

    def _load_raw_img(self, path):
        im = Image.open(path).convert("L").resize(self.img_size, Image.Resampling.BILINEAR)
        return np.array(im, dtype=np.float32)

    def _load_raw_mask(self, path):
        m = Image.open(path).convert("L").resize(self.img_size, Image.Resampling.NEAREST)
        return np.array(m, dtype=np.int64)

    @staticmethod
    def _zscore(arr):
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    def __getitem__(self, idx):
        study = self.studies[idx]

        # 1. Load raw Sagittal & Axial arrays
        sag_img = self._load_raw_img(study["sag_img"])
        sag_mask = self._load_raw_mask(study["sag_mask"])

        ax_imgs = [self._load_raw_img(p) for p in study["ax_imgs"]]
        ax_masks = [self._load_raw_mask(p) for p in study["ax_masks"]]

        # 2. Apply synchronized spatial & intensity augmentations
        if self.sag_tf is not None:
            aug_sag = self.sag_tf(image=sag_img, mask=sag_mask)
            sag_img, sag_mask = aug_sag["image"], aug_sag["mask"]

        if self.ax_tf is not None:
            aug_ax = self.ax_tf(
                image=ax_imgs[0], image1=ax_imgs[1], image2=ax_imgs[2],
                mask=ax_masks[0], mask1=ax_masks[1], mask2=ax_masks[2],
            )
            ax_imgs = [aug_ax["image"], aug_ax["image1"], aug_ax["image2"]]
            ax_masks = [aug_ax["mask"], aug_ax["mask1"], aug_ax["mask2"]]

        # 3. Z-score normalize after intensity augmentations
        sag_tensor = torch.from_numpy(self._zscore(sag_img)).unsqueeze(0).float()             # [1, H, W]
        sag_mask_tensor = torch.from_numpy(sag_mask).long()                                  # [H, W]

        ax_stack = torch.from_numpy(np.stack([self._zscore(x) for x in ax_imgs], axis=0)).float()  # [3, H, W]
        ax_masks_tensor = torch.from_numpy(np.stack(ax_masks, axis=0)).long()                      # [3, H, W]
        labels = torch.from_numpy(study["labels"]).float()                                         # [3, 3]

        return sag_tensor, ax_stack, sag_mask_tensor, ax_masks_tensor, labels


# ==============================================================================
# 4. DUAL-STREAM STACKED RESNET MTL MODEL
# ==============================================================================
class PatientLumbarMTL(nn.Module):
    def __init__(self, encoder_name="resnet34", sag_classes=4, ax_classes=3):
        super().__init__()
        self.ax_classes = ax_classes
        self.sag_unet = smp.Unet(encoder_name=encoder_name, encoder_weights="imagenet", in_channels=1, classes=sag_classes)
        self.ax_unet = smp.Unet(encoder_name=encoder_name, encoder_weights="imagenet", in_channels=3, classes=3 * ax_classes)

        bottleneck_dim = self.sag_unet.encoder.out_channels[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pathology_head = nn.Sequential(
            nn.Linear(bottleneck_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 3 * 3),
        )

    def forward(self, sag_x, ax_stack_x):
        sag_feats = self.sag_unet.encoder(sag_x)
        ax_feats = self.ax_unet.encoder(ax_stack_x)

        sag_seg = self.sag_unet.segmentation_head(self.sag_unet.decoder(sag_feats))

        B, _, H, W = ax_stack_x.shape
        ax_raw = self.ax_unet.segmentation_head(self.ax_unet.decoder(ax_feats))
        ax_seg = ax_raw.view(B, 3, self.ax_classes, H, W)

        fused = torch.cat([
            torch.flatten(self.pool(sag_feats[-1]), 1),
            torch.flatten(self.pool(ax_feats[-1]), 1),
        ], dim=1)
        path_logits = self.pathology_head(fused).view(B, 3, 3)

        return sag_seg, ax_seg, path_logits


# ==============================================================================
# 5. TRAINING & VALIDATION METRICS LOOP
# ==============================================================================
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
        sag_mask, ax_masks, labels = sag_mask.to(device), ax_masks.to(device), labels.to(device)

        optimizer.zero_grad()
        pred_sag, pred_ax, pred_path = model(sag_img, ax_stack)

        loss_sag = 0.5 * ce(pred_sag, sag_mask) + 0.5 * dice(pred_sag, sag_mask)
        loss_ax = sum(
            0.5 * ce(pred_ax[:, lvl], ax_masks[:, lvl]) + 0.5 * dice(pred_ax[:, lvl], ax_masks[:, lvl])
            for lvl in range(3)
        ) / 3.0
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
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # Automatically balances rare disorders

    total_loss = 0.0
    for sag_img, ax_stack, sag_mask, ax_masks, labels in loader:
        sag_img, ax_stack = sag_img.to(device), ax_stack.to(device)
        sag_mask, ax_masks, labels = sag_mask.to(device), ax_masks.to(device), labels.to(device)

        optimizer.zero_grad()
        pred_sag, pred_ax, pred_path = model(sag_img, ax_stack)

        loss_sag = 0.5 * ce(pred_sag, sag_mask) + 0.5 * dice(pred_sag, sag_mask)
        loss_ax = sum(
            0.5 * ce(pred_ax[:, lvl], ax_masks[:, lvl]) + 0.5 * dice(pred_ax[:, lvl], ax_masks[:, lvl])
            for lvl in range(3)
        ) / 3.0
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
        lvl_ax_dices = [compute_multiclass_dice(pred_ax[:, lvl], ax_masks[:, lvl], num_classes=3) for lvl in range(3)]
        ax_dices_all.append(np.mean(lvl_ax_dices, axis=0))

        # 3. Collect Pathology Predictions & Ground Truth [N, 3 levels, 3 disorders]
        probs = torch.sigmoid(pred_path).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())

    mean_sag_dice = np.mean(sag_dices_all, axis=0)  # [L3-L4, L4-L5, L5-S1]
    mean_ax_dice = np.mean(ax_dices_all, axis=0)    # [Disc, Spinal Canal]

    y_prob = np.concatenate(all_probs, axis=0).reshape(-1, 3)    # Flatten levels -> [N*3, 3 disorders]
    y_true = np.concatenate(all_targets, axis=0).reshape(-1, 3)
    y_pred = (y_prob >= threshold).astype(int)
    disorders = ["Herniation", "LSS", "Bulge"]
    cls_metrics = {}
    for j, name in enumerate(disorders):
        # Guard against validation splits missing a positive class
        auroc = roc_auc_score(y_true[:, j], y_prob[:, j]) if len(np.unique(y_true[:, j])) > 1 else float("nan")
        f1 = f1_score(y_true[:, j], y_pred[:, j], zero_division=0)
        cls_metrics[name] = {"AUROC": round(auroc, 3), "F1": round(f1, 3)}
    return {
    "sag_dice": {"L3-L4": round(mean_sag_dice[0], 3), "L4-L5": round(mean_sag_dice[1], 3), "L5-S1": round(mean_sag_dice[2], 3)},
    "ax_dice": {"Disc": round(mean_ax_dice[0], 3), "Canal": round(mean_ax_dice[1], 3)},
    "pathology": cls_metrics,
    "composite_score": float(np.mean(mean_sag_dice) + np.mean(mean_ax_dice) + np.nanmean([m["AUROC"] for m in cls_metrics.values()])),
    }



#==============================================================================
# 6. MAIN RUNNER WITH CHECKPOINTING
#==============================================================================

if __name__ == "main":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_studies, val_studies = build_patient_studies("label.csv", val_size=0.2)
    train_loader = DataLoader(CompleteLumbarStudyDataset(train_studies, is_train=True), batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(CompleteLumbarStudyDataset(val_studies, is_train=False), batch_size=8, shuffle=False, num_workers=2)
    model = PatientLumbarMTL(encoder_name="resnet34").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    best_score = -1.0
    for epoch in range(1, 31):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_stats = validate_epoch(model, val_loader, device)
        scheduler.step()
        print(f"\nEpoch {epoch:02d} | Train Loss: {train_loss:.4f}")
        print(f"  Sagittal Dice : {val_stats['sag_dice']}")
        print(f"  Axial Dice    : {val_stats['ax_dice']}")
        print(f"  Pathology     : {val_stats['pathology']}")
    if val_stats["composite_score"] > best_score:
        best_score = val_stats["composite_score"]
    torch.save(model.state_dict(), "best_lumbar_mtl.pt")
    print("  --> Saved new best model checkpoint!")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_studies, val_studies = build_patient_studies("label.csv", val_size=0.2)
    pos_weights = compute_pos_weights(train_studies, device)
    print("Computed [Level x Disorder] pos_weights:\n", pos_weights.cpu().numpy().round(2))

    train_loader = DataLoader(CompleteLumbarStudyDataset(train_studies, is_train=True), batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(CompleteLumbarStudyDataset(val_studies, is_train=False), batch_size=8, shuffle=False, num_workers=2)

    model = PatientLumbarMTL(encoder_name="resnet34").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_score = -1.0
    for epoch in range(1, 31):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, pos_weight=pos_weights)
        val_stats = validate_epoch(model, val_loader, device)
        scheduler.step()

        if val_stats["composite_score"] > best_score:
            best_score = val_stats["composite_score"]
            torch.save(model.state_dict(), "best_lumbar_mtl.pt")

    # Load best checkpoint and visualize a validation patient
    model.load_state_dict(torch.load("best_lumbar_mtl.pt", map_location=device))
    visualize_patient_prediction(model, val_studies[0], device, save_path="val_patient_0_report.png")
