"""Patient-level dataset for volumes created by the process stacker."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset


class StackedLumbarDataset(Dataset):
    """Load three series volumes and pre-imaging clinical inputs per patient.

    The three channels are selected independently at the center slice of each
    volume. They are not represented as spatially registered or level-matched
    acquisitions. Clinical fields are sourced only from an explicit safe
    allowlist; post-scan labels are returned separately as task targets.
    """

    LEVELS = ("L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1")
    SERIES = ("T1_TSE_SAG", "T2_TSE_SAG", "T2_TSE_TRA")
    NUMERIC_CONTEXT_COLUMNS = ("age", "symptom_duration_days")
    BINARY_CONTEXT_COLUMNS = ("symptom_radicular",)
    CATEGORICAL_CONTEXT_COLUMNS = {
        "sex": ("female", "male", "other"),
    }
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

    def __init__(
        self,
        volume_root: str | Path = Path("data") / "prepared" / "stack",
        labels_csv: str | Path = Path("data") / "labels.csv",
        data_root: str | Path = Path("."),
        image_size: Tuple[int, int] = (224, 224),
        series: Sequence[str] = SERIES,
        context_mode: str = "csv_labels",
    ) -> None:
        """Validate local inputs and read labels without creating files.

        Args:
            volume_root: Root containing ``<SERIES>/<PATIENT_ID>/volume.pt``.
            labels_csv: Patient-level CSV with ``patient_id`` and targets.
            data_root: Base directory for relative mask paths.
            image_size: In-plane shape for central 2D slices.
            series: Exactly three ordered series used as image channels.
            context_mode: ``csv_labels`` or ``clinical_bert``.

        Raises:
            FileNotFoundError: If the label CSV or a referenced volume is absent.
            ValueError: If the label schema, series, or context is invalid.
        """
        self.volume_root = Path(volume_root)
        self.labels_csv = Path(labels_csv)
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.series = tuple(series)
        self.context_mode = context_mode
        if not self.labels_csv.is_file():
            raise FileNotFoundError(f"Patient label CSV does not exist: {self.labels_csv}")
        if len(self.series) != 3 or len(set(self.series)) != 3:
            raise ValueError("Exactly three distinct image series are required.")
        if image_size != (224, 224):
            raise ValueError("This pipeline expects 224x224 model input slices.")
        if context_mode not in ("csv_labels", "clinical_bert"):
            raise ValueError(f"Unsupported context_mode: {context_mode}")

        with self.labels_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            self.fieldnames = tuple(reader.fieldnames or ())
            if "patient_id" not in self.fieldnames:
                raise ValueError(f"{self.labels_csv} must contain a patient_id column.")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"No patient rows found in {self.labels_csv}.")
        self._validate_patient_ids()
        self.context_columns: List[str] = []
        self.context_feature_names: List[str] = []
        if context_mode == "csv_labels":
            self._validate_context_columns()
        else:
            self._validate_note_column()
        self._validate_volume_files()
        self.context_dim = len(self.context_feature_names)

    def __len__(self) -> int:
        """Return the number of patient rows."""
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return three center slices, context, and masked task targets."""
        row = self.rows[index]
        patient_id = row["patient_id"].strip()
        channels = [
            self._load_center_slice(
                self.volume_root / series / patient_id / "volume.pt"
            )
            for series in self.series
        ]
        context: Any = (
            self._tabular_context(row)
            if self.context_mode == "csv_labels"
            else self._clinical_note(row)
        )
        return {
            "image": torch.stack(channels, dim=0),
            "context": context,
            "targets": self._targets(row),
            "patient_id": patient_id,
        }

    def _validate_patient_ids(self) -> None:
        """Reject empty or duplicate identifiers before resolving volumes."""
        patient_ids = [row.get("patient_id", "").strip() for row in self.rows]
        if any(not patient_id for patient_id in patient_ids):
            raise ValueError("patient_id values must be non-empty.")
        if any(
            patient_id in (".", "..")
            or "/" in patient_id
            or "\\" in patient_id
            or Path(patient_id).is_absolute()
            for patient_id in patient_ids
        ):
            raise ValueError("patient_id values must be safe single path components.")
        if len(patient_ids) != len(set(patient_ids)):
            raise ValueError("labels.csv must have exactly one row per patient_id.")

    def _validate_context_columns(self) -> None:
        """Select available safe fields without synthesizing absent values."""
        self.context_columns = [
            column
            for column in self.NUMERIC_CONTEXT_COLUMNS + self.BINARY_CONTEXT_COLUMNS
            if column in self.fieldnames
        ]
        if "sex" in self.fieldnames:
            self.context_columns.append("sex")
        if not self.context_columns:
            raise ValueError(
                "csv_labels mode requires at least one allowlisted pre-imaging "
                "field (age, symptom_duration_days, sex, symptom_radicular); "
                "refusing to fabricate features."
            )
        self.context_feature_names = [
            column for column in self.NUMERIC_CONTEXT_COLUMNS
            if column in self.context_columns
        ]
        if "sex" in self.context_columns:
            self.context_feature_names.extend(
                f"sex_{category}"
                for category in self.CATEGORICAL_CONTEXT_COLUMNS["sex"]
            )
        if "symptom_radicular" in self.context_columns:
            self.context_feature_names.append("symptom_radicular")
    def _validate_note_column(self) -> None:
        """Require an explicitly named pre-imaging note field."""
        if not {"referral_note", "pre_imaging_note"}.intersection(self.fieldnames):
            raise ValueError(
                "clinical_bert mode requires referral_note or pre_imaging_note; "
                "post-scan impressions are prohibited."
            )

    def _validate_volume_files(self) -> None:
        """Fail early if any patient/series volume is missing."""
        volume_root = self.volume_root.resolve()
        volume_paths = [
            (self.volume_root / series / row["patient_id"].strip() / "volume.pt").resolve()
            for row in self.rows
            for series in self.series
        ]
        if any(
            path != volume_root and volume_root not in path.parents
            for path in volume_paths
        ):
            raise ValueError("Resolved volume paths must remain beneath volume_root.")
        missing = [path for path in volume_paths if not path.is_file()]
        if missing:
            preview = ", ".join(str(path) for path in missing[:5])
            raise FileNotFoundError(
                f"Missing {len(missing)} required volume.pt file(s): {preview}"
            )

    def _load_center_slice(self, path: Path) -> Tensor:
        """Load a 3D stack and resize its independently selected center slice."""
        volume = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(volume, dict):
            if "volume" not in volume:
                raise ValueError(f"Expected a tensor or a dict with 'volume' in {path}.")
            volume = volume["volume"]
        if not isinstance(volume, Tensor):
            volume = torch.as_tensor(np.asarray(volume))
        if volume.ndim == 2:
            volume = volume.unsqueeze(0)
        if volume.ndim == 4:
            if volume.shape[0] == 1:
                volume = volume.squeeze(0)
            elif volume.shape[1] == 1:
                volume = volume.squeeze(1)
            else:
                raise ValueError(f"Expected a single-channel stack in {path}, got {volume.shape}.")
        if volume.ndim != 3 or min(volume.shape) < 1:
            raise ValueError(
                f"Expected a [Depth,Height,Width] volume in {path}, "
                f"got {volume.shape}."
            )
        center = volume.shape[0] // 2
        image = volume[center].to(dtype=torch.float32)
        if not torch.isfinite(image).all():
            raise ValueError(f"Non-finite pixel values found in {path}.")
        return F.interpolate(
            image[None, None],
            size=self.image_size,
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    def _tabular_context(self, row: Dict[str, str]) -> Tensor:
        """Encode the fixed safe demographic/symptom field schema."""
        values: List[float] = []
        for column in self.NUMERIC_CONTEXT_COLUMNS:
            if column in self.context_columns:
                values.append(self._parse_float(row[column], column))
        if "sex" in self.context_columns:
            sex = row["sex"].strip().lower()
            categories = self.CATEGORICAL_CONTEXT_COLUMNS["sex"]
            if sex not in categories:
                raise ValueError(f"Unsupported pre-imaging sex category: {row['sex']!r}")
            values.extend(float(sex == category) for category in categories)
        if "symptom_radicular" in self.context_columns:
            values.append(self._parse_binary(row["symptom_radicular"]))
        return torch.tensor(values, dtype=torch.float32)

    def _clinical_note(self, row: Dict[str, str]) -> str:
        """Return only the referral or explicitly pre-imaging note."""
        note = row.get("referral_note", "").strip()
        if not note:
            note = row.get("pre_imaging_note", "").strip()
        if not note:
            raise ValueError("Each clinical_bert sample needs a pre-imaging note.")
        return note

    def _targets(self, row: Dict[str, str]) -> Dict[str, Any]:
        """Parse available segmentation, coordinates, and pathology labels."""
        height, width = self.image_size
        segmentation = torch.full((height, width), -100, dtype=torch.long)
        mask_value = row.get("segmentation_mask", "").strip()
        if mask_value:
            mask_path = Path(mask_value)
            if not mask_path.is_absolute():
                mask_path = self.data_root / mask_path
            resolved_mask = mask_path.resolve()
            resolved_root = self.data_root.resolve()
            if resolved_mask != resolved_root and resolved_root not in resolved_mask.parents:
                raise ValueError("Segmentation mask paths must remain beneath data_root.")
            mask_path = resolved_mask
            if not mask_path.is_file():
                raise FileNotFoundError(f"Segmentation mask does not exist: {mask_path}")
            with Image.open(mask_path) as source:
                mask_array = np.asarray(source.convert("L")).copy()
            mask = torch.from_numpy(mask_array.astype(np.float32))[None, None]
            segmentation = F.interpolate(
                mask, size=self.image_size, mode="nearest"
            )[0, 0].long()
            if torch.any((segmentation < 0) | (segmentation > 12)):
                raise ValueError(f"Segmentation mask classes must be in [0,12]: {mask_path}")

        coordinates = torch.full((len(self.LEVELS), 2), float("nan"))
        morphology = torch.full((len(self.LEVELS),), -100, dtype=torch.long)
        detection = torch.full((len(self.LEVELS),), -100, dtype=torch.long)
        zones = torch.full((len(self.LEVELS), len(self.ZONE_CLASSES)), float("nan"))
        for level_index, level in enumerate(self.LEVELS):
            suffix = level.replace("-", "_")
            self._parse_coordinates(row, suffix, coordinates, level_index)
            self._parse_morphology(
                row, suffix, morphology, detection, level_index
            )
            self._parse_detection(row, suffix, detection, level_index)
            self._parse_zones(row, suffix, zones, level_index)
        return {
            "segmentation": segmentation,
            "coordinates": coordinates,
            "pathology": {
                "morphology": morphology,
                "detection": detection,
                "zones": zones,
            },
        }

    @staticmethod
    def _parse_coordinates(
        row: Dict[str, str], suffix: str, target: Tensor, level_index: int
    ) -> None:
        """Parse optional normalized ``(y,x)`` JSON coordinates."""
        raw = row.get(f"coordinates_{suffix}", "").strip()
        if not raw:
            return
        parsed = json.loads(raw)
        values = [parsed["y"], parsed["x"]] if isinstance(parsed, dict) else parsed
        if len(values) != 2:
            raise ValueError(f"coordinates_{suffix} must contain exactly (y,x).")
        point = torch.tensor([float(values[0]), float(values[1])], dtype=torch.float32)
        if not torch.isfinite(point).all() or torch.any((point < 0) | (point > 1)):
            raise ValueError(f"coordinates_{suffix} must be finite and normalized to [0,1].")
        target[level_index] = point

    def _parse_morphology(
        self,
        row: Dict[str, str],
        suffix: str,
        morphology: Tensor,
        detection: Tensor,
        level_index: int,
    ) -> None:
        """Map pathology labels to classification and binary detection targets."""
        value = row.get(f"morphology_{suffix}", "").strip().lower()
        if not value:
            return
        if value in ("herniation", "disc herniation"):
            detection[level_index] = 1
            return
        if value not in self.MORPHOLOGY_CLASSES:
            raise ValueError(f"Unknown morphology label for {suffix}: {value!r}")
        class_index = self.MORPHOLOGY_CLASSES[value]
        morphology[level_index] = class_index
        detection[level_index] = int(class_index != 0)

    @staticmethod
    def _parse_detection(
        row: Dict[str, str], suffix: str, detection: Tensor, level_index: int
    ) -> None:
        """Parse an optional explicit per-level detection annotation."""
        value = row.get(f"detection_{suffix}", "").strip().lower()
        if not value:
            return
        positive = {"1", "true", "yes", "y", "positive", "bulge", "herniation"}
        negative = {"0", "false", "no", "n", "negative", "normal", "none"}
        if value in positive:
            detection[level_index] = 1
        elif value in negative:
            detection[level_index] = 0
        else:
            raise ValueError(f"Unknown detection label for {suffix}: {value!r}")

    def _parse_zones(
        self, row: Dict[str, str], suffix: str, zones: Tensor, level_index: int
    ) -> None:
        """Parse optional semicolon-delimited axial-zone targets."""
        value = row.get(f"zone_{suffix}", "").strip()
        if not value:
            return
        zones[level_index] = torch.zeros(len(self.ZONE_CLASSES), dtype=torch.float32)
        for zone in (part.strip().lower() for part in value.split(";")):
            if zone not in self.ZONE_CLASSES:
                raise ValueError(f"Unknown axial zone for {suffix}: {zone!r}")
            zones[level_index, self.ZONE_CLASSES.index(zone)] = 1.0

    @staticmethod
    def _parse_float(value: str, column: str) -> float:
        """Parse a finite required numeric input."""
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must be a non-empty numeric pre-imaging input.") from error
        if not math.isfinite(number):
            raise ValueError(f"{column} must be finite.")
        return number

    @staticmethod
    def _parse_binary(value: str) -> float:
        """Parse common boolean-like clinical symptom values."""
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "y"):
            return 1.0
        if normalized in ("0", "false", "no", "n"):
            return 0.0
        raise ValueError(f"symptom_radicular must be boolean-like, got {value!r}.")
