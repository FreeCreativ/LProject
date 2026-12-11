import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class PatientLumbarMTL(nn.Module):
    """Lumbar multi-task model.

    Inputs:
        sag_x:      [B, 1, H, W]              primary sagittal (T2)
        ax_stack_x: [B, L, 1, H, W]           one image per disc level

    Outputs:
        sag_seg:    [B, C_sag, H, W]          | None when segmentation disables it
        ax_seg:     [B, L, C_ax, H, W]        | None
        path_logits:[B, L, T]

    ``segmentation``:
        "both"          sagittal + axial seg heads
        "axial_only"    axial only (sagittal encoder still runs for pathology)
        "sagittal_only" sagittal only
        "none"          pathology only
    """

    def __init__(
        self,
        encoder_name="resnet34",
        in_channels=1,
        sag_classes=6,               # MASK_CLASSES
        ax_classes=1,                # binary disc mask per level
        n_levels=3,
        n_targets=3,
        segmentation="both",
        dropout=0.3,
        encoder_weights="imagenet",
    ):
        super().__init__()
        if segmentation not in ("both", "axial_only", "sagittal_only", "none"):
            raise ValueError(f"unknown segmentation mode: {segmentation!r}")

        self.segmentation = segmentation
        self.n_levels = n_levels
        self.n_targets = n_targets
        self.sag_classes = sag_classes
        self.ax_classes = ax_classes
        self.in_channels = in_channels

        self.sag_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=sag_classes,
        )
        self.ax_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=ax_classes,
        )

        sag_feat_dim = self.sag_unet.encoder.out_channels[-1]
        ax_feat_dim  = self.ax_unet.encoder.out_channels[-1]
        fused_dim    = sag_feat_dim + ax_feat_dim * n_levels

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pathology_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_levels * n_targets),
        )

    def forward(self, sag_x, ax_stack_x):
        B, L, C = ax_stack_x.shape[0], ax_stack_x.shape[1], ax_stack_x.shape[2]
        assert L == self.n_levels, f"expected {self.n_levels} levels, got {L}"
        assert C == self.in_channels, \
            f"encoder expects {self.in_channels}-channel input, got {C}"

        # ---- Sagittal ----
        sag_feats = self.sag_unet.encoder(sag_x)
        sag_seg = None
        if self.segmentation in ("both", "sagittal_only"):
            sag_seg = self.sag_unet.segmentation_head(
                self.sag_unet.decoder(sag_feats),
            )

        # ---- Axial: batch all levels through the shared encoder ----
        ax_flat = ax_stack_x.reshape(B * L, C, *ax_stack_x.shape[3:])
        ax_feats_flat = self.ax_unet.encoder(ax_flat)

        ax_seg = None
        if self.segmentation in ("both", "axial_only"):
            seg_flat = self.ax_unet.segmentation_head(
                self.ax_unet.decoder(ax_feats_flat),
            )
            H, W = seg_flat.shape[-2:]
            ax_seg = seg_flat.view(B, L, self.ax_classes, H, W)

        # Per-level pooled features: [B*L, feat] → [B, L, feat] → [B, L*feat]
        ax_pooled = self.pool(ax_feats_flat[-1]).flatten(1)
        ax_pooled = ax_pooled.view(B, L, -1).flatten(1, 2)

        # ---- Fuse for pathology ----
        fused = torch.cat(
            [self.pool(sag_feats[-1]).flatten(1), ax_pooled], dim=1,
        )
        path_logits = self.pathology_head(fused).view(B, L, self.n_targets)

        return sag_seg, ax_seg, path_logits