from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import polars as pl
import torch
from torch.utils.data import Dataset
from torchcodec.decoders import decode_image


class LumbarDataset(Dataset):
    """Group a variable number of sagittal/axial images per disc level."""

    VIEWS = ("sagittal", "axial")
    DISC_LEVELS = ("L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1")
    DISC_IDS = {f"D{index}": level for index, level in enumerate(DISC_LEVELS, 1)}
    PATHOLOGY_LABELS = (
        "lumbar_spinal_stenosis",
        "disc_bulge",
        "herniation",
    )
    _POSITIVE = {"1", "true", "yes", "y", "present", "positive"}
    _NEGATIVE = {"0", "false", "no", "n", "absent", "negative"}
    _SAGITTAL_PATTERN = re.compile(r"(?:^|[^a-z])(?:sag|sagittal)(?:$|[^a-z])", re.I)
    _AXIAL_PATTERN = re.compile(
        r"(?:^|[^a-z])(?:ax|axial|tra|trans|transverse|transversal)(?:$|[^a-z])",
        re.I,
    )


    def __init__(
            self,
            labels_csv: str | Path,
            images_root: str | Path,
            image_size: Tuple[int, int] = (128, 128),
            transform=None,
            target_transform=None,
    ) -> None:
        super().__init__()
        self.images_root = Path(images_root)
        self.image_size = image_size
        self.transform = transform
        self.target_transform = target_transform

        df = pl.read_csv(labels_csv)

        # Normalize string labels ("yes", "1", "absent", etc.) to 1.0 / 0.0 in Polars
        df = df.with_columns(
            [
                pl.col(col)
                .cast(pl.String)
                .str.strip_chars()
                .str.to_lowercase()
                .replace_strict(
                    {
                        **{k: 1.0 for k in self._POSITIVE},
                        **{k: 0.0 for k in self._NEGATIVE},
                    },
                    default=0.0,
                )
                .alias(col)
                for col in self.PATHOLOGY_LABELS
                if col in df.columns
            ]
        )

        # Convert to native Python records so PyTorch DataLoader workers stay fast & fork-safe
        self.records = df.to_dicts()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]

        # Replace "image_path" with your actual filename column name
        img_path = self.images_root / record["image_path"]
        image = decode_image(str(img_path))

        label = torch.tensor(
            [record[col] for col in self.PATHOLOGY_LABELS],
            dtype=torch.float32,
        )

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label
