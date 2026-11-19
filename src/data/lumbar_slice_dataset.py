"""Load three-view lumbar MRI slices, pre-imaging context, and task targets."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


class LumbarSpine2DDataset(Dataset):
    """Provide matched 2D MRI views, safe context inputs, and optional targets.

    The CSV is one row per patient/level-matched slice triplet. Its target
    columns are used only to populate ``targets``; context is constructed from
    a strict pre-imaging allowlist. If the manifest is absent, a deterministic
    synthetic sample can be enabled for smoke tests.
    """

    LEVELS = ("L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1")
    SAFE_NUMERIC_COLUMNS = ("age", "symptom_duration_days")
    SAFE_BINARY_COLUMNS = ("symptom_radicular",)
    SAFE_CATEGORICAL_COLUMNS = {"sex": ("female", "male", "other")}
    MORPHOLOGY_CLASSES = {
        "normal": 0,
        "disc bulge": 1,
        "bulge": 1,
        "protrusion": 2,
        "extrusion": 3,
        "sequestration": 4,
    }
    ZONE_CLASSES = (
        "central",
        "left subarticular",
        "right subarticular",
        "left foraminal",
        "right foraminal",
        "extraforaminal",
    )
    SEGMENTATION_CLASSES = {
        "background": 0,
        "vertebra_l1": 1,
        "vertebra_l2": 2,
        "vertebra_l3": 3,
        "vertebra_l4": 4,
        "vertebra_l5": 5,
        "vertebra_s1": 6,
        "disc_l1_l2": 7,
        "disc_l2_l3": 8,
        "disc_l3_l4": 9,
        "disc_l4_l5": 10,
        "disc_l5_s1": 11,
        "thecal_sac": 12,
    }

    def __init__(
        self,
        data_dir: str | Path = "data",
        context_mode: Literal["clinical_bert", "csv_labels"] = "csv_labels",
        image_size: Tuple[int, int] = (256, 256),
        manifest_name: str = "labels.csv",
        allow_synthetic_fallback: bool = True,
    ) -> None:
        """Initialize the dataset and load the optional CSV manifest.

        Args:
            data_dir: Directory containing the CSV and referenced image files.
            context_mode: Select referral-note text or structured safe fields.
            image_size: Output image height and width.
            manifest_name: CSV file name relative to ``data_dir``.
            allow_synthetic_fallback: Permit one synthetic example if the CSV
                is missing. Disable this for real training or evaluation.
        """
        if context_mode not in ("clinical_bert", "csv_labels"):
            raise ValueError(f"Unsupported context_mode: {context_mode}")
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions.")

        self.data_dir = Path(data_dir)
        self.context_mode = context_mode
        self.image_size = image_size
        self.manifest_path = self.data_dir / manifest_name
        self.synthetic = not self.manifest_path.is_file()
        self.rows: List[Dict[str, str]] = []
        if self.synthetic:
            if not allow_synthetic_fallback:
                raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        else:
            with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
                self.rows = list(csv.DictReader(stream))
            if not self.rows:
                raise ValueError(f"Manifest contains no samples: {self.manifest_path}")

        self.context_feature_names = self._get_context_feature_names()
        self.context_dim = len(self.context_feature_names)

    def __len__(self) -> int:
        """Return the number of manifest rows or one synthetic example."""
        return len(self.rows) if not self.synthetic else 1

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return a sample with image, context, and independently masked targets.

        Args:
            index: Row index in the manifest, or zero for synthetic data.

        Returns:
            A dictionary containing ``image`` [3,H,W], ``context``, and
            ``targets``. Missing labels use an ignore index or NaN.
        """
        if self.synthetic:
            return self._synthetic_sample()

        row = self.rows[index]
        image = torch.stack(
            [
                self._load_image(row.get(column, ""), is_mask=False)
                for column in ("sagittal_t1", "sagittal_t2", "axial_t2")
            ],
            dim=0,
        )
        return {
            "image": image,
            "context": self._context_for_row(row),
            "targets": self._targets_for_row(row),
            "patient_id": row.get("patient_id", str(index)),
        }

    def _get_context_feature_names(self) -> List[str]:
        """Return the fixed schema of allowed structured clinical inputs."""
        names = list(self.SAFE_NUMERIC_COLUMNS)
        names.extend(("sex_female", "sex_male", "sex_other"))
        names.extend(self.SAFE_BINARY_COLUMNS)
        return names

    def _context_for_row(self, row: Dict[str, str]) -> Any:
        """Build context exclusively from pre-imaging fields."""
        if self.context_mode == "clinical_bert":
            note = row.get("referral_note", row.get("pre_imaging_note", ""))
            return note or ""

        features: List[float] = []
        for column in self.SAFE_NUMERIC_COLUMNS:
            features.append(self._to_float(row.get(column, "")))
        sex = (row.get("sex", "") or "").strip().lower()
        features.extend(float(sex == category) for category in self.SAFE_CATEGORICAL_COLUMNS["sex"])
        features.append(self._to_binary(row.get("symptom_radicular", "")))
        return torch.tensor(features, dtype=torch.float32)

    def _targets_for_row(self, row: Dict[str, str]) -> Dict[str, Any]:
        """Parse post-scan labels without exposing them as encoder inputs."""
        height, width = self.image_size
        segmentation = torch.full((height, width), -100, dtype=torch.long)
        mask_path = row.get("segmentation_mask", "")
        if mask_path:
            segmentation = self._load_image(mask_path, is_mask=True).long()

        coordinates = torch.full((len(self.LEVELS), 2), float("nan"))
        for level_index, level in enumerate(self.LEVELS):
            suffix = level.replace("-", "_")
            coordinate_value = row.get(f"coordinates_{suffix}", "")
            if coordinate_value:
                parsed = json.loads(coordinate_value)
                if isinstance(parsed, dict):
                    coordinates[level_index] = torch.tensor(
                        [float(parsed["y"]), float(parsed["x"])], dtype=torch.float32
                    )
                else:
                    coordinates[level_index] = torch.tensor(parsed, dtype=torch.float32)

        morphology_target = torch.full((len(self.LEVELS),), -100, dtype=torch.long)
        zone_target = torch.full((len(self.LEVELS), len(self.ZONE_CLASSES)), float("nan"))
        for level_index, level in enumerate(self.LEVELS):
            suffix = level.replace("-", "_")
            morphology_value = (row.get(f"morphology_{suffix}", "") or "").strip().lower()
            if morphology_value:
                if morphology_value not in self.MORPHOLOGY_CLASSES:
                    raise ValueError(f"Unknown morphology label: {morphology_value}")
                morphology_target[level_index] = self.MORPHOLOGY_CLASSES[morphology_value]

            zone_value = (row.get(f"zone_{suffix}", "") or "").strip()
            if zone_value:
                zone_target[level_index] = torch.zeros(len(self.ZONE_CLASSES))
                for zone in (value.strip().lower() for value in zone_value.split(";")):
                    if zone not in self.ZONE_CLASSES:
                        raise ValueError(f"Unknown axial zone label: {zone}")
                    zone_target[level_index, self.ZONE_CLASSES.index(zone)] = 1.0

        return {
            "segmentation": segmentation,
            "coordinates": coordinates,
            "pathology": {"morphology": morphology_target, "zones": zone_target},
        }

    def _load_image(self, value: str, is_mask: bool) -> Tensor:
        """Load a grayscale image or NumPy/DICOM slice and resize it."""
        if not value:
            raise ValueError("Every real sample must provide all three MRI paths.")
        path = Path(value)
        if not path.is_absolute():
            path = self.data_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Referenced image does not exist: {path}")

        if path.suffix.lower() == ".npy":
            array = np.load(path)
        elif path.suffix.lower() in (".ima", ".dcm"):
            try:
                import pydicom
            except ImportError as error:
                raise RuntimeError("Install the pinned pydicom dependency to read DICOM slices.") from error
            array = pydicom.dcmread(str(path)).pixel_array
        else:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"))

        array = np.asarray(array)
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D slice at {path}, got shape {array.shape}.")
        if is_mask:
            image_tensor = torch.as_tensor(array.copy(), dtype=torch.float32)[None, None]
            resized = torch.nn.functional.interpolate(
                image_tensor, size=self.image_size, mode="nearest"
            )[0, 0].long()
            return resized

        array = array.astype(np.float32, copy=False)
        low, high = np.percentile(array, (1.0, 99.0))
        if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
            normalized = np.zeros_like(array, dtype=np.float32)
        else:
            normalized = np.clip((array - low) / (high - low), 0.0, 1.0)
        image_tensor = torch.from_numpy(normalized.copy())[None, None]
        return torch.nn.functional.interpolate(
            image_tensor, size=self.image_size, mode="bilinear", align_corners=False
        )[0, 0]

    def _synthetic_sample(self) -> Dict[str, Any]:
        """Create a stable synthetic sample for setup and shape smoke tests."""
        generator = torch.Generator().manual_seed(7)
        height, width = self.image_size
        context: Any
        if self.context_mode == "clinical_bert":
            context = "Low back pain with radicular symptoms; referred for lumbar MRI."
        else:
            context = torch.zeros(self.context_dim, dtype=torch.float32)
        return {
            "image": torch.rand((3, height, width), generator=generator),
            "context": context,
            "targets": {
                "segmentation": torch.zeros((height, width), dtype=torch.long),
                "coordinates": torch.full((len(self.LEVELS), 2), 0.5),
                "pathology": {
                    "morphology": torch.zeros((len(self.LEVELS),), dtype=torch.long),
                    "zones": torch.zeros((len(self.LEVELS), len(self.ZONE_CLASSES))),
                },
            },
            "patient_id": "synthetic-smoke-test",
        }

    @staticmethod
    def _to_float(value: Optional[str]) -> float:
        """Convert an optional numeric field to a finite neutral-safe value."""
        try:
            parsed = float(value) if value not in (None, "") else 0.0
        except ValueError as error:
            raise ValueError(f"Expected a numeric pre-imaging feature, got {value!r}.") from error
        return parsed if math.isfinite(parsed) else 0.0

    @staticmethod
    def _to_binary(value: Optional[str]) -> float:
        """Convert common yes/no encodings to a binary pre-imaging value."""
        normalized = (value or "").strip().lower()
        if normalized in ("1", "true", "yes", "y"):
            return 1.0
        if normalized in ("", "0", "false", "no", "n"):
            return 0.0
        raise ValueError(f"Expected a boolean-like symptom value, got {value!r}.")
