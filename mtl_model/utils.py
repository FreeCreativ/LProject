import albumentations as A
import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

LEVEL_MAP = {"L3-L4": 0, "L4-L5": 1, "L5-S1": 2}


def build_patient_studies(csv_path, val_size=0.2, seed=42):
    axial_df = pl.read_csv(csv_path)
    sag_df = pl.read_csv(csv_path)

    axial_df = axial_df.with_columns(
        pl.col("level")
        .str.strip_chars()
        .str.to_uppercase()
        .replace_strict(LEVEL_MAP, default=None)
        .alias("level_idx"),
    )

    studies = []
    for pid, group in axial_df.groupby("patient_id"):
        group = group.sort_values("level_idx")
        studies.append({
            "patient_id": pid,
            "sag_img": group["sag_img_path"].iloc[0],
            "sag_mask": group["sag_mask_path"].iloc[0],
            "ax_imgs": tuple(group["ax_img_path"].tolist()),  # (L3-L4, L4-L5, L5-S1)
            "ax_masks": tuple(group["ax_mask_path"].tolist()),  # (L3-L4, L4-L5, L5-S1)
            "labels": group[["herniation", "lss", "bulge"]].values.astype(np.float32),
            # [3, 3]
        })

    return train_test_split(studies, test_size=val_size, random_state=seed)


def get_transforms(is_train=True):
    if not is_train:
        return None, None

    # Sagittal: NO vertical/horizontal flips (preserves anterior/posterior & L3->S1
    # order)
    sag_transform = A.Compose([
        A.Affine(
            scale=(0.92, 1.08),
            translate_percent=(-0.04, 0.04),
            rotate=(-7, 7),
            p=0.7,
        ),
        A.RandomBrightnessContrast(
            brightness_range=(0.15, 0.15),
            contrast_range=(0.15, 0.15),
            p=0.5,
        ),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
    ])

    # Axial: Horizontal flip IS anatomically valid (left/right symmetry) + shared
    # across all 3 levels
    ax_transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.04, 0.04),
                rotate=(-10, 10),
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_range=(0.15, 0.15),
                contrast_range=(0.15, 0.15),
                p=0.5,
            ),
        ],
        additional_targets={
            "image1": "image", "image2": "image",
            "mask1": "mask", "mask2": "mask",
        },
    )
    return sag_transform, ax_transform
