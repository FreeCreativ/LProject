"""Variable-view lumbar MRI dataset with patient/disc-level labels."""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


class DynamicLumbarSpineDataset(Dataset):
    """Group a variable number of sagittal/axial images per disc level.

    ``images_csv`` is a long-format table with one row per image. A separate
    labels CSV may provide one row per ``patient_id`` and ``disc_level``.
    """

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
        images_csv: str | Path,
        *,
        labels_csv: Optional[str | Path] = None,
        image_root: Optional[str | Path] = None,
        image_size: Tuple[int, int] = (128, 128),
    ) -> None:
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions.")
        self.images_csv = Path(images_csv)
        if not self.images_csv.is_file():
            raise FileNotFoundError(f"Image manifest not found: {self.images_csv}")
        self.image_root = Path(image_root) if image_root is not None else self.images_csv.parent
        self.image_size = image_size

        with self.images_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            image_rows = list(csv.DictReader(stream))
        if not image_rows:
            raise ValueError(f"Image manifest contains no rows: {self.images_csv}")

        labels_by_case = self._read_labels(Path(labels_csv)) if labels_csv else {}
        self.samples: List[Dict[str, Any]] = []
        grouped_images: Dict[Tuple[str, str], Dict[str, List[Path]]] = {}
        patient_sagittal_images: Dict[str, List[Path]] = defaultdict(list)
        for line_number, row in enumerate(image_rows, start=2):
            patient_id = self._normalize_patient_id(row.get("patient_id"))
            if not patient_id:
                raise ValueError(f"{self.images_csv}:{line_number}: patient_id is required")
            image_path = self._image_path(row, line_number)
            view = self._classify_view(row, image_path, line_number)
            disc_level = self._disc_level(row, line_number, required=False)
            if disc_level is None:
                if view != "sagittal":
                    raise ValueError(
                        f"{self.images_csv}:{line_number}: axial images require "
                        "disc_level or disc_id"
                    )
                patient_sagittal_images[patient_id].append(image_path)
                continue
            key = (patient_id, disc_level)
            views = grouped_images.setdefault(
                key, {view_name: [] for view_name in self.VIEWS}
            )
            views[view].append(image_path)

        for patient_id, paths in patient_sagittal_images.items():
            case_keys = {
                key for key in grouped_images if key[0] == patient_id
            } | {
                key for key in labels_by_case if key[0] == patient_id
            }
            if not case_keys:
                raise ValueError(
                    f"No disc levels found for patient {patient_id!r} to attach "
                    "the unlevelled sagittal images to."
                )
            for key in case_keys:
                grouped_images.setdefault(
                    key, {view_name: [] for view_name in self.VIEWS}
                )["sagittal"].extend(paths)

        for (patient_id, disc_level), views in sorted(grouped_images.items()):
            target_values = labels_by_case.get(
                (patient_id, disc_level), {name: float("nan") for name in self.PATHOLOGY_LABELS}
            )
            self.samples.append(
                {
                    "patient_id": patient_id,
                    "disc_level": disc_level,
                    "views": {
                        view: sorted(paths, key=str) for view, paths in views.items()
                    },
                    "targets": torch.tensor(
                        [target_values[name] for name in self.PATHOLOGY_LABELS],
                        dtype=torch.float32,
                    ),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        return {
            "views": {
                view: torch.stack(
                    [self._load_image(path) for path in paths], dim=0
                )
                if paths
                else torch.empty((0, 1, *self.image_size), dtype=torch.float32)
                for view, paths in sample["views"].items()
            },
            "targets": {"pathology_presence": sample["targets"].clone()},
            "patient_id": sample["patient_id"],
            "disc_level": sample["disc_level"],
        }

    def _read_labels(
        self, path: Path
    ) -> Dict[Tuple[str, str], Dict[str, float]]:
        if not path.is_file():
            raise FileNotFoundError(f"Pathology labels not found: {path}")
        result: Dict[Tuple[str, str], Dict[str, float]] = {}
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or ())
            required_fields = {"patient_id", *self.PATHOLOGY_LABELS}
            missing_fields = required_fields - fields
            if missing_fields:
                raise ValueError(
                    f"{path}: missing required columns: "
                    f"{', '.join(sorted(missing_fields))}"
                )
            if not ({"disc_level", "disc_id"} & fields):
                raise ValueError(f"{path}: requires a disc_level or disc_id column")
            for line_number, row in enumerate(reader, start=2):
                patient_id = (row.get("patient_id") or "").strip()
                patient_id = self._normalize_patient_id(patient_id)
                if not patient_id:
                    raise ValueError(f"{path}:{line_number}: patient_id is required")
                disc_level = self._disc_level(row, line_number, path)
                target: Dict[str, float] = {}
                for label in self.PATHOLOGY_LABELS:
                    value = (row.get(label) or "").strip().lower()
                    if not value:
                        target[label] = float("nan")
                    elif value in self._POSITIVE:
                        target[label] = 1.0
                    elif value in self._NEGATIVE:
                        target[label] = 0.0
                    else:
                        raise ValueError(
                            f"{path}:{line_number}: {label} must be a binary "
                            f"presence label or blank, got {value!r}"
                        )

                key = (patient_id, disc_level)
                if key in result:
                    previous = result[key]
                    for label in self.PATHOLOGY_LABELS:
                        old, new = previous[label], target[label]
                        if math.isfinite(old) and math.isfinite(new) and old != new:
                            raise ValueError(
                                f"{path}:{line_number}: conflicting {label} "
                                f"labels for {patient_id}/{disc_level}"
                            )
                        if not math.isfinite(old):
                            previous[label] = new
                else:
                    result[key] = target
        return result

    def _disc_level(
        self,
        row: Dict[str, str],
        line_number: int,
        source: Optional[Path] = None,
        *,
        required: bool = True,
    ) -> Optional[str]:
        value = (row.get("disc_level") or "").strip().upper()
        if value in self.DISC_LEVELS:
            return value

        if value in self.DISC_IDS:
            return self.DISC_IDS[value]
        disc_id = (row.get("disc_id") or "").strip().upper()
        sagittal_slice = disc_id.endswith(("_SL", "_SC", "_SR"))
        if value in {"SAG", "SAGITTAL"} and (not disc_id or sagittal_slice):
            return None

        match = re.search(r"(?:^|_)D([1-5])$", disc_id)
        if match:
            return self.DISC_IDS[f"D{match.group(1)}"]
        if disc_id in self.DISC_IDS:
            return self.DISC_IDS[disc_id]
        if not value and not disc_id and not required:
            return None
        filename = source or self.images_csv
        raise ValueError(
            f"{filename}:{line_number}: disc_level must be one of "
            f"{', '.join(self.DISC_LEVELS)} or disc_id must be D1-D5"
        )

    def _image_path(self, row: Dict[str, str], line_number: int) -> Path:
        value = (row.get("image_path") or "").strip()
        source_path: Optional[Path] = None
        if value:
            path = Path(value)
            source_path = path
        else:
            series = (row.get("canonical_series") or "").strip()
            filename = (row.get("filename") or "").strip()
            source = (row.get("source") or "").strip()
            if series and filename:
                path = (
                    Path(filename)
                    if self.images_csv.parent.name == series
                    else Path(series) / filename
                )
            elif source:
                path = Path(source)
            else:
                raise ValueError(
                    f"{self.images_csv}:{line_number}: image_path or "
                    "canonical_series plus filename is required"
                )
        if not path.is_absolute():
            path = self.image_root / path
        if path.is_file():
            return path

        series = (row.get("canonical_series") or "").strip()
        if series:
            patient_id = self._normalize_patient_id(row.get("patient_id"))
            disc_id = (row.get("disc_id") or row.get("disc_level") or "").strip()
            disc_match = re.search(r"D([1-5])$", disc_id, re.IGNORECASE)
            if series.upper().endswith("_TRA") and disc_match:
                filename = f"{patient_id}_D{disc_match.group(1)}.png"
            elif source_path is not None:
                filename = f"{patient_id}_{source_path.stem}.png"
            else:
                filename = (row.get("filename") or "").strip()
            exported_path = self.image_root / series / filename
            if filename and exported_path.is_file():
                return exported_path

        raise FileNotFoundError(
            f"{self.images_csv}:{line_number}: image does not exist: {path}"
        )

    def _classify_view(
        self, row: Dict[str, str], image_path: Path, line_number: int
    ) -> str:
        explicit_view = (row.get("view") or "").strip().lower()
        if explicit_view in {"sagital", "saggital"}:
            explicit_view = "sagittal"
        elif explicit_view in {"transversal", "transverse", "tra"}:
            explicit_view = "axial"
        if explicit_view in self.VIEWS:
            return explicit_view
        if explicit_view:
            raise ValueError(
                f"{self.images_csv}:{line_number}: unsupported view {explicit_view!r}"
            )

        descriptions = " ".join(
            row.get(name, "") or ""
            for name in ("canonical_series", "series_source", "series_description", "sequence")
        )
        has_sagittal = bool(self._SAGITTAL_PATTERN.search(descriptions))
        has_axial = bool(self._AXIAL_PATTERN.search(descriptions))
        if has_sagittal != has_axial:
            return "sagittal" if has_sagittal else "axial"

        if image_path.suffix.lower() in (".dcm", ".ima"):
            try:
                import pydicom
            except ImportError as error:
                raise RuntimeError("pydicom is required to classify DICOM orientation.") from error
            dataset = pydicom.dcmread(str(image_path), stop_before_pixels=True)
            orientation = getattr(dataset, "ImageOrientationPatient", None)
            if orientation is not None and len(orientation) == 6:
                row_direction = np.asarray(orientation[:3], dtype=np.float64)
                column_direction = np.asarray(orientation[3:], dtype=np.float64)
                normal = np.abs(np.cross(row_direction, column_direction))
                if normal[0] >= normal[2] and normal[0] >= normal[1]:
                    return "sagittal"
                if normal[2] >= normal[0] and normal[2] >= normal[1]:
                    return "axial"
                raise ValueError(
                    f"{self.images_csv}:{line_number}: coronal DICOM view is "
                    "not supported by this classifier"
                )
        raise ValueError(
            f"{self.images_csv}:{line_number}: cannot classify view; provide "
            "view or a series description containing SAG or TRA/AX"
        )

    @staticmethod
    def _normalize_patient_id(value: Optional[str]) -> str:
        patient_id = (value or "").strip()
        return patient_id.zfill(4) if patient_id.isdigit() else patient_id

    def _load_image(self, path: Path) -> Tensor:
        if path.suffix.lower() == ".npy":
            array = np.load(path)
        elif path.suffix.lower() in (".ima", ".dcm"):
            import pydicom

            array = pydicom.dcmread(str(path)).pixel_array
        else:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"))

        array = np.asarray(array)
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D image at {path}, got shape {array.shape}.")
        array = array.astype(np.float32, copy=False)
        low, high = np.percentile(array, (1.0, 99.0))
        if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
            normalized = np.zeros_like(array, dtype=np.float32)
        else:
            normalized = np.clip((array - low) / (high - low), 0.0, 1.0)
        tensor = torch.from_numpy(normalized.copy())[None, None]
        return torch.nn.functional.interpolate(
            tensor, size=self.image_size, mode="bilinear", align_corners=False
        )[0]


def collate_dynamic_views(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable counts of images per view and return presence masks."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    views: Dict[str, Tensor] = {}
    masks: Dict[str, Tensor] = {}
    for view in DynamicLumbarSpineDataset.VIEWS:
        max_count = max(sample["views"][view].shape[0] for sample in batch)
        padded_count = max(1, max_count)
        height, width = batch[0]["views"][view].shape[-2:]
        images = torch.zeros(
            (len(batch), padded_count, 1, height, width), dtype=torch.float32
        )
        mask = torch.zeros((len(batch), padded_count), dtype=torch.bool)
        for batch_index, sample in enumerate(batch):
            count = sample["views"][view].shape[0]
            if count:
                images[batch_index, :count] = sample["views"][view]
                mask[batch_index, :count] = True
        views[view] = images
        masks[view] = mask

    return {
        "views": views,
        "view_masks": masks,
        "targets": {
            "pathology_presence": torch.stack(
                [sample["targets"]["pathology_presence"] for sample in batch]
            )
        },
        "patient_id": [sample["patient_id"] for sample in batch],
        "disc_level": [sample["disc_level"] for sample in batch],
    }
