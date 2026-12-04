import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from itertools import cycle

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

LEVEL_MAP = {"L3-L4": 0, "L4-L5": 1, "L5-S1": 2}


# ==============================================================================
# 1. PATIENT-LEVEL CSV PARSER & SPLITTER
# ==============================================================================
def build_patient_studies(csv_path, val_size=0.2, seed=42):
    """
    Expects label.csv with columns:
    patient_id, sag_img_path, sag_mask_path, ax_img_path, ax_mask_path, level, herniation, lss, bulge
    (If your segmentation masks are in a separate CSV, merge them on ['patient_id', 'level'] first.)
    """
    df = pd.read_csv(csv_path)
    df["level_idx"] = df["level"].str.strip().str.upper().map(LEVEL_MAP)

    studies = []
    for pid, group in df.groupby("patient_id"):
        # Sort strictly in anatomical order: L3-L4 (0) -> L4-L5 (1) -> L5-S1 (2)
        group = group.sort_values("level_idx")

        studies.append({
            "patient_id": pid,
            "sag_img": group["sag_img_path"].iloc[0],
            "sag_mask": group["sag_mask_path"].iloc[0] if "sag_mask_path" in group else None,
            "ax_imgs": tuple(group["ax_img_path"].tolist()),      # (L3-L4, L4-L5, L5-S1)
            "ax_masks": tuple(group["ax_mask_path"].tolist()) if "ax_mask_path" in group else None,
            "labels": group[["herniation", "lss", "bulge"]].values.astype(np.float32),  # [3, 3]
        })

    train_studies, val_studies = train_test_split(studies, test_size=val_size, random_state=seed)
    return train_studies, val_studies


# ==============================================================================
# 2. PILLOW PATIENT STUDY DATASET (Returns Images, Masks, and Pathology Labels)
# ==============================================================================
class CompleteLumbarStudyDataset(Dataset):
    def __init__(self, studies, img_size=(256, 256), include_masks=True):
        self.studies = studies
        self.img_size = img_size
        self.include_masks = include_masks

    def __len__(self):
        return len(self.studies)

    def _load_img(self, path):
        im = Image.open(path).convert("L").resize(self.img_size, Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.float32)
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    def _load_mask(self, path):
        m = Image.open(path).convert("L").resize(self.img_size, Image.Resampling.NEAREST)
        return np.array(m, dtype=np.int64)

    def __getitem__(self, idx):
        study = self.studies[idx]

        sag_img = torch.from_numpy(self._load_img(study["sag_img"])).unsqueeze(0).float()  # [1, H, W]
        ax_stack = torch.from_numpy(
            np.stack([self._load_img(p) for p in study["ax_imgs"]], axis=0)
        ).float()  # [3, H, W]
        labels = torch.from_numpy(study["labels"]).float()  # [3 levels, 3 disorders]

        if not self.include_masks or study["sag_mask"] is None:
            return sag_img, ax_stack, labels

        sag_mask = torch.from_numpy(self._load_mask(study["sag_mask"])).long()  # [H, W]
        ax_masks = torch.from_numpy(
            np.stack([self._load_mask(p) for p in study["ax_masks"]], axis=0)
        ).long()  # [3, H, W]

        return sag_img, ax_stack, sag_mask, ax_masks, labels


# ==============================================================================
# 3. DUAL-STREAM STACKED RESNET MTL MODEL
# ==============================================================================
class PatientLumbarMTL(nn.Module):
    def __init__(self, encoder_name="resnet34", sag_classes=4, ax_classes=3):
        super().__init__()
        self.ax_classes = ax_classes

        # Stream 1: Sagittal ResNet U-Net
        self.sag_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights="imagenet", in_channels=1, classes=sag_classes
        )

        # Stream 2: 3-Channel Stacked Axial ResNet U-Net
        self.ax_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights="imagenet", in_channels=3, classes=3 * ax_classes
        )

        bottleneck_dim = self.sag_unet.encoder.out_channels[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Joint Pathology Head: [3 levels (L3-L4, L4-L5, L5-S1) x 3 disorders (Herniation, LSS, Bulge)]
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
        ax_seg = ax_raw.view(B, 3, self.ax_classes, H, W)  # [B, 3 levels, C, H, W]

        fused = torch.cat([
            torch.flatten(self.pool(sag_feats[-1]), 1),
            torch.flatten(self.pool(ax_feats[-1]), 1),
        ], dim=1)
        path_logits = self.pathology_head(fused).view(B, 3, 3)

        return sag_seg, ax_seg, path_logits


# ==============================================================================
# 4. SINGLE-PASS TRAINING & INFERENCE
# ==============================================================================
def train_one_epoch(model, loader, optimizer, device, cls_weight=0.5):
    model.train()
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    bce = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    for sag_img, ax_stack, sag_mask, ax_masks, labels in loader:
        sag_img, ax_stack = sag_img.to(device), ax_stack.to(device)
        sag_mask, ax_masks = sag_mask.to(device), ax_masks.to(device)
        labels = labels.to(device)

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
def predict_patient(model, sag_path, ax_paths_tuple, device, img_size=(256, 256), threshold=0.5):
    """Runs 1 full patient study (1 Sagittal + 3 Axial slices) in a single forward pass."""
    model.eval()

    def load_arr(p):
        im = Image.open(p).convert("L").resize(img_size, Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.float32)
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    sag_t = torch.from_numpy(load_arr(sag_path)).unsqueeze(0).unsqueeze(0).to(device)
    ax_t = torch.from_numpy(np.stack([load_arr(p) for p in ax_paths_tuple], axis=0)).unsqueeze(0).to(device)

    sag_logits, ax_logits, path_logits = model(sag_t, ax_t)

    sag_mask = torch.argmax(sag_logits, dim=1).squeeze(0).cpu().numpy()       # [H, W]
    ax_masks = torch.argmax(ax_logits, dim=2).squeeze(0).cpu().numpy()        # [3, H, W]
    probs = torch.sigmoid(path_logits).squeeze(0).cpu().numpy()               # [3, 3]

    levels = ["L3-L4", "L4-L5", "L5-S1"]
    disorders = ["Herniation", "LSS", "Bulge"]
    report = {
        lvl: {
            disorders[j]: {"prob": round(float(probs[i, j]), 3), "present": bool(probs[i, j] >= threshold)}
            for j in range(3)
        }
        for i, lvl in enumerate(levels)
    }

    return sag_mask, ax_masks, report
