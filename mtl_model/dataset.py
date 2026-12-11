import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mtl_model.utils import get_transforms

LEVELS = ("L3-L4", "L4-L5", "L5-S1")
MASK_CLASSES = ("DDD", "LDB", "Normal IVD", "SS", "Spondylolisthesis", "TDB")
PRIMARY_SAG_SEQ = "T2_TSE_SAG"


class CompleteLumbarStudyDataset(Dataset):
    """Wraps ``studies`` entries produced by ``data_pipeline.build_patient_studies``.

    Returns a dict per item:
        sag_x:            [1, H, W]           float32, z-scored
        sag_mask:         [C_sag, H, W]       float32 in {0, 1}
        sag_class_valid:  [C_sag]             bool — True where a mask exists
        ax_stack_x:       [L, 1, H, W]        float32, z-scored per level
        ax_masks:         [L, H, W]           float32 in {0, 1}
        ax_mask_valid:    [L]                 bool
        labels:           [L, T]              float32
        patient_id:       str
    """

    def __init__(
        self,
        studies,
        *,
        image_root,
        sag_mask_root,
        ax_mask_root,
        img_size=(256, 256),
        is_train=True,
        sag_classes=MASK_CLASSES,
        primary_sag_seq=PRIMARY_SAG_SEQ,
    ):
        self.studies = studies
        self.image_root = image_root
        self.sag_mask_root = sag_mask_root
        self.ax_mask_root = ax_mask_root
        self.img_size = img_size
        self.sag_classes = tuple(sag_classes)
        self.primary_sag_seq = primary_sag_seq
        self.sag_tf, self.ax_tf = get_transforms(
            is_train=is_train, n_sag_masks=len(self.sag_classes),
        )

    def __len__(self):
        return len(self.studies)

    def _load_img(self, rel):
        p = self.image_root / rel
        im = Image.open(p).convert("L").resize(
            self.img_size, Image.Resampling.BILINEAR,
        )
        return np.array(im, dtype=np.float32)

    def _load_mask(self, rel):
        """Load a mask as binary {0, 1} uint8. Missing path → all-zero."""
        if rel is None:
            H, W = self.img_size
            return np.zeros((H, W), dtype=np.uint8)
        p = (self.sag_mask_root if False else None)  # placeholder; set by caller
        # The caller picks the root per channel via _stack_*; this method
        # just handles a concrete Path string.
        m = Image.open(p).convert("L").resize(
            self.img_size, Image.Resampling.NEAREST,
        )
        return (np.array(m) > 127).astype(np.uint8)

    # ---- internal helpers ----
    def _load_mask_from(self, root, rel):
        if rel is None:
            H, W = self.img_size
            return np.zeros((H, W), dtype=np.uint8), False
        path = root / rel
        m = Image.open(path).convert("L").resize(
            self.img_size, Image.Resampling.NEAREST,
        )
        return (np.array(m) > 127).astype(np.uint8), True

    def _stack_sag_masks(self, study):
        """Build [C_sag, H, W] binary + [C_sag] bool from sag_masks_by_seq."""
        seq_masks = study["sag_masks_by_seq"].get(self.primary_sag_seq, {})
        H, W = self.img_size
        channels = np.zeros((len(self.sag_classes), H, W), dtype=np.uint8)
        valid = np.zeros(len(self.sag_classes), dtype=bool)
        for i, cls in enumerate(self.sag_classes):
            rel = seq_masks.get(cls)
            arr, ok = self._load_mask_from(self.sag_mask_root, rel)
            channels[i] = arr
            valid[i] = ok
        return channels, valid

    def _stack_ax_masks(self, study):
        """Build [L, H, W] binary + [L] bool from ax_by_level[lvl]['mask']."""
        H, W = self.img_size
        channels = np.zeros((len(LEVELS), H, W), dtype=np.uint8)
        valid = np.zeros(len(LEVELS), dtype=bool)
        for i, lvl in enumerate(LEVELS):
            rel = study["ax_by_level"][lvl]["mask"]
            arr, ok = self._load_mask_from(self.ax_mask_root, rel)
            channels[i] = arr
            valid[i] = ok
        return channels, valid

    @staticmethod
    def _zscore(arr):
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    def __getitem__(self, index):
        study = self.studies[index]

        # ---- Load images ----
        sag_img = self._load_img(study["sag_img"])            # [H, W]
        ax_imgs = [self._load_img(p) for p in study["ax_imgs"]]  # 3 × [H, W]

        # ---- Load masks (binary + valid flags) ----
        sag_masks, sag_valid = self._stack_sag_masks(study)   # [C,H,W], [C]
        ax_masks,  ax_valid  = self._stack_ax_masks(study)    # [L,H,W], [L]

        # ---- Sagittal augmentation: image + 6 masks together ----
        if self.sag_tf is not None:
            sag_kwargs = {"image": sag_img}
            for i, m in enumerate(sag_masks):
                sag_kwargs[f"mask{i}"] = m
            aug = self.sag_tf(**sag_kwargs)
            sag_img = aug["image"]
            sag_masks = np.stack(
                [aug[f"mask{i}"] for i in range(len(self.sag_classes))], axis=0,
            )

        # ---- Axial augmentation: 3 images + 3 masks ----
        if self.ax_tf is not None:
            aug = self.ax_tf(
                image=ax_imgs[0], image1=ax_imgs[1], image2=ax_imgs[2],
                mask=ax_masks[0], mask1=ax_masks[1], mask2=ax_masks[2],
            )
            ax_imgs = [aug["image"], aug["image1"], aug["image2"]]
            ax_masks = np.stack(
                [aug["mask"], aug["mask1"], aug["mask2"]], axis=0,
            )

        # ---- Tensorize ----
        sag_x = torch.from_numpy(self._zscore(sag_img)).unsqueeze(0).float()  # [1,H,W]
        sag_mask_t = torch.from_numpy(sag_masks).float()                      # [C,H,W]
        sag_class_valid = torch.from_numpy(sag_valid)                         # [C]

        ax_stack = torch.from_numpy(
            np.stack([self._zscore(x) for x in ax_imgs], axis=0),
        ).float().unsqueeze(1)                                                # [L,1,H,W]
        ax_masks_t = torch.from_numpy(ax_masks).float()                       # [L,H,W]
        ax_mask_valid = torch.from_numpy(ax_valid)                            # [L]

        labels = torch.from_numpy(study["labels"]).float()                    # [L,T]

        return {
            "sag_x":           sag_x,
            "sag_mask":        sag_mask_t,
            "sag_class_valid": sag_class_valid,
            "ax_stack_x":      ax_stack,
            "ax_masks":        ax_masks_t,
            "ax_mask_valid":   ax_mask_valid,
            "labels":          labels,
            "patient_id":      study["patient_id"],
        }