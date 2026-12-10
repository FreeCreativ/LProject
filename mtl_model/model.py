import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class PatientLumbarMTL(nn.Module):
    def __init__(self, encoder_name="resnet34", sag_classes=4, ax_classes=3):
        super().__init__()
        self.ax_classes = ax_classes
        self.sag_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights="imagenet", in_channels=1,
            classes=sag_classes,
        )
        self.ax_unet = smp.Unet(
            encoder_name=encoder_name, encoder_weights="imagenet", in_channels=3,
            classes=3 * ax_classes,
        )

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

        fused = torch.cat(
            [
                torch.flatten(self.pool(sag_feats[-1]), 1),
                torch.flatten(self.pool(ax_feats[-1]), 1),
            ], dim=1,
        )
        path_logits = self.pathology_head(fused).view(B, 3, 3)

        return sag_seg, ax_seg, path_logits
