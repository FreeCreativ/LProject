import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mtl_model.utils import get_transforms

LEVEL_MAP = {"L3-L4": 0, "L4-L5": 1, "L5-S1": 2}


class CompleteLumbarStudyDataset(Dataset):
    def __init__(self, studies, img_size=(256, 256), is_train=True):
        self.studies = studies
        self.img_size = img_size
        self.sag_tf, self.ax_tf = get_transforms(is_train=is_train)

    def __len__(self):
        return len(self.studies)

    def _load_raw_img(self, path):
        im = Image.open(path).convert("L").resize(
            self.img_size,
            Image.Resampling.BILINEAR,
        )
        return np.array(im, dtype=np.float32)

    def _load_raw_mask(self, path):
        m = Image.open(path).convert("L").resize(
            self.img_size,
            Image.Resampling.NEAREST,
        )
        return np.array(m, dtype=np.int64)

    @staticmethod
    def _zscore(arr):
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    def __getitem__(self, index):
        study = self.studies[index]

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
        sag_tensor = torch.from_numpy(self._zscore(sag_img)).unsqueeze(
            0,
        ).float()  # [1, H, W]
        sag_mask_tensor = torch.from_numpy(sag_mask).long()  # [H, W]

        ax_stack = torch.from_numpy(
            np.stack([self._zscore(x) for x in ax_imgs], axis=0),
        ).float()  # [3, H, W]
        ax_masks_tensor = torch.from_numpy(
            np.stack(ax_masks, axis=0),
        ).long()  # [3, H, W]
        labels = torch.from_numpy(study["labels"]).float()  # [3, 3]

        return sag_tensor, ax_stack, sag_mask_tensor, ax_masks_tensor, labels
