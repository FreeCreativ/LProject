"""Training data pipeline for the dynamic lumbar MRI model.

Consumes ``data/studies.json`` produced by ``lumbar_mri_prep.ipynb`` §4.
No pandas, no sklearn — Polars + NumPy + Pillow only.

Image paths in ``studies.json`` are relative to ``EXTRACTION_ROOT``; mask
paths (``sag_masks_by_seq.*.*``) are relative to ``SAG_MASK_ROOT``; axial
mask paths (``ax_by_level.*.mask``) are relative to ``AX_MASK_ROOT``. The
training Dataset reattaches anchors at load time.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import albumentations as A
import numpy as np
import polars as pl
from PIL import Image

LEVELS = ("L3-L4", "L4-L5", "L5-S1")

# Canonical sagittal class order (matches prep §3.5 / labeled_images folders).
MASK_CLASSES = ("DDD", "LDB", "Normal IVD", "SS", "Spondylolisthesis", "TDB")


# ---------------------------------------------------------------------------
# Mask loaders
# ---------------------------------------------------------------------------
def load_multichannel_mask(
    masks_by_class: dict[str, str | None],
    masks_root: Path,
    target_size: tuple[int, int],
    classes: tuple[str, ...] = MASK_CLASSES,
) -> np.ndarray:
    """Load per-class binary sagittal masks into ``[C, H, W]`` uint8.

    Missing or unannotated classes yield all-zero channels.
    """
    H, W = target_size
    out = np.zeros((len(classes), H, W), dtype=np.uint8)
    for i, cls in enumerate(classes):
        rel = masks_by_class.get(cls)
        if not rel:
            continue
        path = masks_root / Path(rel)
        if not path.is_file():
            continue
        arr = np.asarray(Image.open(path).convert("L").resize((W, H)))
        out[i] = (arr > 127).astype(np.uint8)
    return out


def load_axial_mask(
    mask_rel: str | None,
    masks_root: Path,
    target_size: tuple[int, int],
    *,
    mode: str = "binary",
) -> np.ndarray | None:
    """Load one axial mask as ``[H, W]`` uint8. ``None`` if unannotated."""
    if mask_rel is None:
        return None
    path = masks_root / Path(mask_rel)
    if not path.is_file():
        return None
    H, W = target_size
    arr = np.asarray(Image.open(path).convert("L").resize((W, H)))
    if mode == "binary":
        return (arr > 127).astype(np.uint8)
    return arr.astype(np.uint8)


# ---------------------------------------------------------------------------
# Patient split
# ---------------------------------------------------------------------------
def build_patient_studies(
    json_path: str | Path,
    val_size: float = 0.2,
    seed: int = 42,
    stratify_on_lss: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Read ``studies.json`` and split into (train, val) lists of study dicts.

    Each study dict:
        {
          "patient_id": str,
          "sag_img":  str,                       # T2 representative slice
          "sag_imgs": tuple[str, str],           # (T2, T1)
          "sag_masks_by_seq": {T2_TSE_SAG: {cls: path|None}, T1_TSE_SAG: {...}},
          "ax_imgs":  tuple[str, str, str],
          "ax_masks": tuple[str|None, str|None, str|None],   # level mask paths
          "labels":   np.ndarray,                # (3 levels, 3 targets)
        }
    Target order: (herniation, lss, bulge).
    """
    data = json.loads(Path(json_path).read_text())
    df = pl.from_dicts(data, infer_schema_length=None)

    if stratify_on_lss:
        lss_by_level = [
            pl.col("labels").struct.field(lvl).struct.field("lss") > 0.5
            for lvl in LEVELS
        ]
        df = df.with_columns(pl.any_horizontal(*lss_by_level).alias("_lss_any"))
        n_lss_pos = df.filter(pl.col("_lss_any")).height
        if n_lss_pos < 2:
            warnings.warn(
                f"stratify_on_lss=True but only {n_lss_pos} LSS-positive "
                "patients exist; split cannot guarantee LSS coverage in val.",
                stacklevel=2,
            )
        split = (
            df.select("patient_id", "_lss_any")
            .with_columns(
                pl.col("patient_id").hash(seed=seed).rank("ordinal")
                .over("_lss_any").alias("_r"),
                pl.len().over("_lss_any").alias("_n"),
            )
            .with_columns(
                pl.when(pl.col("_n") >= 2)
                .then(
                    pl.max_horizontal(
                        (pl.col("_n") * val_size).round().cast(pl.Int64),
                        pl.lit(1, dtype=pl.Int64),
                    ),
                )
                .otherwise(pl.lit(0, dtype=pl.Int64)).alias("_n_val"),
            )
            .with_columns((pl.col("_r") <= pl.col("_n_val")).alias("_val"))
        )
    else:
        n_val = max(1, int(round(df.height * val_size)))
        split = (
            df.select("patient_id")
            .with_columns(
                pl.col("patient_id").hash(seed=seed).rank("ordinal").alias("_r"),
            )
            .with_columns((pl.col("_r") <= n_val).alias("_val"))
        )

    val_ids = set(split.filter(pl.col("_val"))["patient_id"].to_list())

    train: list[dict] = []
    val: list[dict] = []
    for r in df.iter_rows(named=True):
        ax = r["ax_by_level"]
        lab = r["labels"]
        study = {
            "patient_id": r["patient_id"],
            "sag_img": r["sag_img"],
            "sag_imgs": tuple(r["sag_imgs"]),
            "sag_masks_by_seq": r["sag_masks_by_seq"],
            "ax_imgs": tuple(ax[lvl]["img"] for lvl in LEVELS),
            "ax_masks": tuple(ax[lvl]["mask"] for lvl in LEVELS),
            "labels": np.asarray(
                [[lab[lvl]["herniation"], lab[lvl]["lss"], lab[lvl]["bulge"]]
                    for lvl in LEVELS],
                dtype=np.float32,
            ),
        }
        (val if r["patient_id"] in val_ids else train).append(study)

    return train, val


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
def get_transforms(
    is_train: bool = True,
) -> tuple[A.Compose | None, A.Compose | None]:
    """Return (sag_transform, ax_transform); both ``None`` at eval time."""
    if not is_train:
        return None, None

    sag_transform = A.Compose([
        A.Affine(
            scale=(0.92, 1.08),
            translate_percent=(-0.04, 0.04),
            rotate=(-7, 7),
            p=0.7,
        ),
        A.RandomBrightnessContrast(
            brightness_range=(-0.15, 0.15),
            contrast_range=(-0.15, 0.15),
            p=0.5,
        ),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
    ])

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
                brightness_range=(-0.15, 0.15),
                contrast_range=(-0.15, 0.15),
                p=0.5,
            ),
        ],
        additional_targets={
            "image1": "image", "image2": "image",
            "mask1": "mask", "mask2": "mask",
        },
    )
    return sag_transform, ax_transform

# def get_transforms(is_train: bool = True, n_sag_masks: int = 6):
#     if not is_train:
#         return None, None
#     sag_additional = {f"mask{i}": "mask" for i in range(n_sag_masks)}
#     sag_transform = A.Compose([...], additional_targets=sag_additional)
#     ax_transform  = A.Compose([...], additional_targets={...})
#     return sag_transform, ax_transform
