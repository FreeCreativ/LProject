import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset


# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
# 1. SEGMENTATION DATASET CLASS(Pillow implementation)
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

class LumbarSegDataset(Dataset):

    def __init__(self, image_paths, mask_paths, img_size=(256, 256), transform=None):
        """
    image_paths: list of file paths to MRI slices
    mask_paths: list of file paths to grayscale masks with pixel values:
    0 = Background, 1 = L3-L4, 2 = L4-L5, 3 = L5-S1
    img_size: tuple of (width, height) for PIL.Image.resize
    """

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load as 8-bit grayscale ('L') using Pillow
        image = Image.open(self.image_paths[idx]).convert("L")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        # Resize: BILINEAR for smooth MRI intensities, NEAREST for discrete mask labels
        image = image.resize(self.img_size, resample=Image.Resampling.BILINEAR)
        mask = mask.resize(self.img_size, resample=Image.Resampling.NEAREST)

        # Convert PIL Images to NumPy arrays
        image = np.array(image, dtype=np.float32)
        mask = np.array(mask, dtype=np.int64)

        # Z-score normalize image intensities
        image = (image - image.mean()) / (image.std() + 1e-8)
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Convert to PyTorch tensors: Image [1, H, W], Mask [H, W]
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask).long()
        return image_tensor, mask_tensor


# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
# 2. HERNIATION DATASET CLASS(Pillow implementation)
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

class LumbarHerniationDataset(Dataset):
    def __init__(self, image_paths, labels, img_size=(256, 256), transform=None):
        """
    image_paths: list of file paths to MRI slices
    labels: list/array of shape [N, 3] with binary flags (0 or 1) for:
    [L3-L4 herniated?, L4-L5 herniated?, L5-S1 herniated?]
    """

        self.image_paths = image_paths
        self.labels = np.array(labels, dtype=np.float32)
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("L")
        image = image.resize(self.img_size, resample=Image.Resampling.BILINEAR)

        # Convert to NumPy and normalize identically to LumbarSegDataset
        image = np.array(image, dtype=np.float32)
        image = (image - image.mean()) / (image.std() + 1e-8)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        # Convert to PyTorch tensors: Image [1, H, W], Label [3]
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        label_tensor = torch.from_numpy(self.labels[idx]).float()
        return image_tensor, label_tensor


# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
# 3. MULTI - TASK LEARNING(MTL) RESNET MODEL CLASS
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

class LumbarMTLResNet(nn.Module):
    def __init__(self, encoder_name="resnet34", seg_classes=4, num_discs=3):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=1,
            classes=seg_classes,
        )

        bottleneck_channels = self.unet.encoder.out_channels[-1]
        self.herniation_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_discs),
        )

    def forward(self, x):
        features = self.unet.encoder(x)
        decoder_out = self.unet.decoder(features)
        seg_logits = self.unet.segmentation_head(decoder_out)
        herniation_logits = self.herniation_head(features[-1])
        return seg_logits, herniation_logits


# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
# 4. TRAINING & PILLOW INFERENCE HELPERS
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

def train_mtl_epoch(model, seg_loader, cls_loader, optimizer, device, cls_weight=0.5):
    model.train()
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    bce_loss = nn.BCEWithLogitsLoss()
    if len(seg_loader) >= len(cls_loader):
        paired_loaders = zip(seg_loader, cycle(cls_loader))
    else:
        paired_loaders = zip(cycle(seg_loader), cls_loader)
    total_epoch_loss = 0.0
    for (seg_imgs, seg_masks), (cls_imgs, cls_labels) in paired_loaders:
        seg_imgs, seg_masks = seg_imgs.to(device), seg_masks.to(device)
    cls_imgs, cls_labels = cls_imgs.to(device), cls_labels.to(device)
    optimizer.zero_grad()
    seg_preds, _ = model(seg_imgs)
    loss_seg = 0.5 * ce_loss(seg_preds, seg_masks) + 0.5 * dice_loss(seg_preds, seg_masks)
    _, cls_preds = model(cls_imgs)
    loss_cls = bce_loss(cls_preds, cls_labels)
    loss = loss_seg + (cls_weight * loss_cls)
    loss.backward()
    optimizer.step()
    total_epoch_loss += loss.item()
    return total_epoch_loss


@torch.no_grad()
def predict_single_mri(model, image_path, device, img_size=(256, 256), threshold=0.5):
    """Loads 1 MRI slice with Pillow and returns both the disc mask and herniation status."""
    model.eval()
    image = Image.open(image_path).convert("L")
    image = image.resize(img_size, resample=Image.Resampling.BILINEAR)
    image = np.array(image, dtype=np.float32)
    image = (image - image.mean()) / (image.std() + 1e-8)
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, H, W]
    seg_logits, herniation_logits = model(tensor)
    pred_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()
    probs = torch.sigmoid(herniation_logits).squeeze(0).cpu().numpy()
    disc_names = ["L3-L4", "L4-L5", "L5-S1"]
    herniation_results = {
        name: {"probability": round(float(p), 3), "herniated": bool(p >= threshold)}
        for name, p in zip(disc_names, probs)
    }
    return pred_mask, herniation_results
