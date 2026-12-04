import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from itertools import cycle


class DecoupledLumbarMTL(nn.Module):
    def __init__(self, encoder_name="resnet34", sag_classes=4, ax_classes=3):
        super().__init__()
        # Build two U-Nets, then tie their ResNet encoders together to share weights
        self.sag_unet = smp.Unet(encoder_name=encoder_name, encoder_weights="imagenet", in_channels=1, classes=sag_classes)
        self.ax_unet = smp.Unet(encoder_name=encoder_name, encoder_weights="imagenet", in_channels=1, classes=ax_classes)
        self.ax_unet.encoder = self.sag_unet.encoder  # Shared ResNet backbone!

        bottleneck_dim = self.sag_unet.encoder.out_channels[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.level_embed = nn.Embedding(3, 32)  # 0: L3-L4, 1: L4-L5, 2: L5-S1

        # Axial Pathology Head (takes only axial features + level ID)
        self.ax_pathology_head = nn.Sequential(
            nn.Linear(bottleneck_dim + 32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 3),  # [Herniation, LSS, Bulge]
        )

    def forward_sagittal(self, sag_x):
        feats = self.sag_unet.encoder(sag_x)
        sag_mask_logits = self.sag_unet.segmentation_head(self.sag_unet.decoder(feats))
        return sag_mask_logits

    def forward_axial(self, ax_x, level_idx):
        feats = self.ax_unet.encoder(ax_x)
        ax_mask_logits = self.ax_unet.segmentation_head(self.ax_unet.decoder(feats))

        ax_vec = torch.flatten(self.pool(feats[-1]), 1)
        lvl_vec = self.level_embed(level_idx)
        path_logits = self.ax_pathology_head(torch.cat([ax_vec, lvl_vec], dim=1))
        return ax_mask_logits, path_logits


# ==============================================================================
# TRAINING LOOP WITH COMPLETELY SEPARATE DATALOADERS
# ==============================================================================
def train_decoupled_epoch(model, sag_seg_loader, ax_seg_loader, ax_path_loader, optimizer, device):
    model.train()
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    bce = nn.BCEWithLogitsLoss()

    # Cycle shorter loaders to match the longest dataset
    max_len = max(len(sag_seg_loader), len(ax_seg_loader), len(ax_path_loader))
    sag_iter = cycle(sag_seg_loader) if len(sag_seg_loader) < max_len else iter(sag_seg_loader)
    ax_seg_iter = cycle(ax_seg_loader) if len(ax_seg_loader) < max_len else iter(ax_seg_loader)
    ax_path_iter = cycle(ax_path_loader) if len(ax_path_loader) < max_len else iter(ax_path_loader)

    total_loss = 0.0
    for _ in range(max_len):
        optimizer.zero_grad()

        # 1. Sagittal Segmentation Step (no axial images needed)
        sag_imgs, sag_masks = next(sag_iter)
        sag_imgs, sag_masks = sag_imgs.to(device), sag_masks.to(device)
        pred_sag = model.forward_sagittal(sag_imgs)
        loss_sag = 0.5 * ce(pred_sag, sag_masks) + 0.5 * dice(pred_sag, sag_masks)

        # 2. Axial Segmentation Step (no sagittal images needed)
        ax_imgs_s, ax_masks_s, _ = next(ax_seg_iter)
        ax_imgs_s, ax_masks_s = ax_imgs_s.to(device), ax_masks_s.to(device)
        pred_ax_m, _ = model.forward_axial(ax_imgs_s, level_idx=torch.zeros(ax_imgs_s.size(0), dtype=torch.long, device=device))
        loss_ax_seg = 0.5 * ce(pred_ax_m, ax_masks_s) + 0.5 * dice(pred_ax_m, ax_masks_s)

        # 3. Axial Pathology Step (uses your label.csv directly!)
        ax_imgs_p, lvl_p, labels_p = next(ax_path_iter)
        ax_imgs_p, lvl_p, labels_p = ax_imgs_p.to(device), lvl_p.to(device), labels_p.to(device)
        _, pred_path = model.forward_axial(ax_imgs_p, lvl_p)
        loss_path = bce(pred_path, labels_p)

        loss = loss_sag + loss_ax_seg + (0.5 * loss_path)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss
