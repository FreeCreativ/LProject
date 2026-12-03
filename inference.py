"""Prepare patient MRI inputs and run the dynamic pathology model."""

from __future__ import annotations

import csv
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch

from process.extract import DEFAULT_SERIES_PATTERNS, _classify_series
from LumbarMTLModel.dataset.dynamic_lumbar_dataset import (
    DynamicLumbarSpineDataset,
    collate_dynamic_views,
)
from LumbarMTLModel.dynamic_view_model import (
    MODEL_ARCHITECTURE_VERSION,
    DynamicViewPathologyModel,
)

_SUPPORTED_SUFFIXES = {".dcm", ".ima", ".png", ".jpg", ".jpeg", ".npy"}
_DISC_BY_INDEX = {3: "L3-L4", 4: "L4-L5", 5: "L5-S1"}


def _patient_id(value: str) -> str:
    stripped = value.strip()
    return stripped.zfill(4) if stripped.isdigit() else stripped


def _read_slice_numbers(path: Path, patient_id: str) -> Optional[Dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Slice index CSV not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) != 4:
                raise ValueError(
                    f"{path}:{line_number}: expected sample ID and three slice indices"
                )
            try:
                row_patient = _patient_id(str(int(row[0].strip())))
                indices = [int(value.strip()) for value in row[1:]]
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: sample ID and indices must be integers"
                ) from error
            if any(index < 1 for index in indices):
                raise ValueError(f"{path}:{line_number}: indices must be positive")
            if row_patient == patient_id:
                return dict(zip(("D3", "D4", "D5"), indices))
    return None


def _series_for_path(
    path: Path, root: Path, compiled_patterns: Dict[str, re.Pattern[str]]
) -> Optional[str]:
    for folder in (path.parent, *path.parent.parents):
        if folder == root.parent:
            break
        series = _classify_series(folder.name, compiled_patterns)
        if series is not None:
            return series
        if folder == root:
            break
    return None


def build_inference_rows(
    input_root: Union[str, Path],
    *,
    patient_id: Optional[str] = None,
    slice_numbers_csv: Optional[Union[str, Path]] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Create image-manifest rows for one patient, using D3-D5 axial images.

    Sagittal images are shared across the three supported disc levels. Axial
    images must either be exported with D3/D4/D5 filenames or selected by the
    supplied headerless slice-index CSV.
    """
    root = Path(input_root).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(root)
    sample_id = _patient_id(patient_id or root.name)
    if not sample_id:
        raise ValueError("A patient ID is required for MRI inference.")

    compiled_patterns = {
        name: re.compile(pattern, re.IGNORECASE)
        for name, pattern in DEFAULT_SERIES_PATTERNS.items()
    }
    slice_map = (
        _read_slice_numbers(Path(slice_numbers_csv).expanduser(), sample_id)
        if slice_numbers_csv is not None
        else None
    )

    discovered: Dict[str, List[Path]] = {name: [] for name in DEFAULT_SERIES_PATTERNS}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        series = _series_for_path(path, root, compiled_patterns)
        if series is None:
            continue
        if root.name.lower() in {"mri", "prepared"} and not path.stem.lower().startswith(
            sample_id.lower() + "_"
        ):
            continue
        discovered[series].append(path)

    if not any(discovered.values()):
        raise ValueError(
            f"No supported MRI images found for patient {sample_id!r} under {root}"
        )

    image_rows: List[Dict[str, str]] = []
    sagittal_files = [
        path
        for series, paths in discovered.items()
        if series.endswith("_SAG")
        for path in paths
    ]
    for disc_id, disc_level in (
        ("D3", "L3-L4"),
        ("D4", "L4-L5"),
        ("D5", "L5-S1"),
    ):
        for path in sagittal_files:
            series = _series_for_path(path, root, compiled_patterns)
            image_rows.append(
                {
                    "patient_id": sample_id,
                    "disc_id": disc_id,
                    "disc_level": disc_level,
                    "image_path": path.relative_to(root).as_posix(),
                    "canonical_series": series or "",
                    "view": "sagittal",
                }
            )

        for series, paths in discovered.items():
            if not series.endswith("_TRA"):
                continue
            for path in paths:
                match = re.search(r"_D([3-5])$", path.stem, re.IGNORECASE)
                if match:
                    image_disc_id = f"D{match.group(1)}"
                    if image_disc_id == disc_id:
                        image_rows.append(
                            {
                                "patient_id": sample_id,
                                "disc_id": disc_id,
                                "disc_level": disc_level,
                                "image_path": path.relative_to(root).as_posix(),
                                "canonical_series": series,
                                "view": "axial",
                            }
                        )
                    continue
                if slice_map is None:
                    if slice_numbers_csv is None and path.suffix.lower() in {
                        ".ima",
                        ".dcm",
                    }:
                        raise ValueError(
                            "Raw axial DICOM inputs need --slice-numbers-csv "
                            "to select the D3/D4/D5 slices."
                        )
                    continue
                selected_index = slice_map[disc_id]
                index_match = re.search(r"_(\d+)$", path.stem)
                if index_match and int(index_match.group(1)) == selected_index:
                    image_rows.append(
                        {
                            "patient_id": sample_id,
                            "disc_id": disc_id,
                            "disc_level": disc_level,
                            "image_path": path.relative_to(root).as_posix(),
                            "canonical_series": series,
                            "view": "axial",
                        }
                    )

    if not image_rows:
        raise ValueError(f"No usable D3-D5 images found for patient {sample_id!r}.")
    for disc_id in ("D3", "D4", "D5"):
        case_rows = [row for row in image_rows if row["disc_id"] == disc_id]
        if not case_rows:
            raise ValueError(f"No images available for {sample_id}_{disc_id}.")
    return sample_id, image_rows


def predict_mri(
    input_root: Union[str, Path],
    checkpoint_path: Union[str, Path],
    *,
    patient_id: Optional[str] = None,
    slice_numbers_csv: Optional[Union[str, Path]] = None,
    output_json: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, object]:
    """Run a trained model on one patient's raw or exported MRI series."""
    checkpoint_file = Path(checkpoint_path).expanduser()
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Trained model checkpoint not found: {checkpoint_file}")
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        checkpoint_file, map_location=selected_device, weights_only=True
    )
    if checkpoint.get("architecture_version") != MODEL_ARCHITECTURE_VERSION:
        raise ValueError(
            "Checkpoint architecture is missing or incompatible with the current "
            f"MONAI model ({MODEL_ARCHITECTURE_VERSION}); retrain with the current "
            "project before running inference."
        )
    pathology_labels = tuple(checkpoint.get("pathology_labels", ()))
    if pathology_labels != DynamicLumbarSpineDataset.PATHOLOGY_LABELS:
        raise ValueError(
            "Checkpoint pathology labels do not match the current prediction schema."
        )

    sample_id, rows = build_inference_rows(
        input_root,
        patient_id=patient_id,
        slice_numbers_csv=slice_numbers_csv,
    )
    with tempfile.TemporaryDirectory(prefix="lumbar_mri_inference_") as temporary:
        manifest_path = Path(temporary) / "images.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=(
                    "patient_id",
                    "disc_id",
                    "disc_level",
                    "image_path",
                    "canonical_series",
                    "view",
                ),
            )
            writer.writeheader()
            writer.writerows(rows)

        dataset = DynamicLumbarSpineDataset(
            manifest_path,
            image_root=Path(input_root).expanduser(),
            image_size=(int(checkpoint["image_size"]),) * 2,
        )
        model = DynamicViewPathologyModel(
            base_channels=int(checkpoint["base_channels"])
        ).to(selected_device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        predictions = []
        with torch.no_grad():
            for case_index in range(len(dataset)):
                batch = collate_dynamic_views([dataset[case_index]])
                views = {
                    name: images.to(selected_device)
                    for name, images in batch["views"].items()
                }
                masks = {
                    name: mask.to(selected_device)
                    for name, mask in batch["view_masks"].items()
                }
                output = model(views, masks)
                scores = output["probabilities"][0].cpu()
                view_scores = output["view_logits"]
                available_views = [
                    view
                    for view_index, view in enumerate(DynamicLumbarSpineDataset.VIEWS)
                    if bool(output["view_present"][0, view_index])
                ]
                predictions.append(
                    {
                        "disc_level": dataset.samples[case_index]["disc_level"],
                        "model_scores": {
                            label: float(scores[label_index])
                            for label_index, label in enumerate(pathology_labels)
                        },
                        "views_used": available_views,
                        "view_model_scores": {
                            view: {
                                label: float(view_scores[view][0].sigmoid()[label_index].cpu())
                                for label_index, label in enumerate(pathology_labels)
                            }
                            for view in available_views
                        },
                    }
                )

    result: Dict[str, object] = {
        "status": "research_prediction_requires_radiologist_review",
        "patient_id": sample_id,
        "checkpoint": str(checkpoint_file),
        "score_note": (
            "Scores are uncalibrated model outputs, not diagnoses or confirmed "
            "clinical probabilities."
        ),
        "predictions": predictions,
    }
    if output_json is not None:
        output_path = Path(output_json).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            import json

            json.dump(result, file, indent=2)
            file.write("\n")
    return result
