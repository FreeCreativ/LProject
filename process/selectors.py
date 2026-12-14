"""Folder resolution and slice-selection helpers for sagittal and axial series."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SERIES_RE = re.compile(r"^(T[12]_TSE_(?:SAG|TRA))", re.IGNORECASE)
SLICE_INDEX_RE = re.compile(r"_(\d+)$")
DISC_LEVELS: Tuple[str, ...] = ("D3", "D4", "D5")


def canonical_series_name(series_name: str) -> str:
    """Map a raw series folder name to its canonical view name (e.g., ``"T2_TSE_SAG"``)."""
    match = SERIES_RE.match(series_name)
    if not match:
        raise ValueError(f"Unrecognized series prefix: {series_name}")
    return match.group(1).upper()


def find_series_dir(root: Path, patient_id: str, series_name: str) -> Path:
    """Locate the series folder for ``patient_id`` and ``series_name`` under ``root``."""
    matches = list(root.glob(f"{patient_id}/*/{series_name}"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        rel_matches = [m.as_posix() for m in matches]
        raise RuntimeError(
            f"Ambiguous folders for {patient_id}/{series_name}: {rel_matches}"
        )

    direct = root / patient_id / series_name
    if direct.is_dir():
        return direct

    raise FileNotFoundError(f"Missing folder for {patient_id}/{series_name}")


def slice_index(path: Path) -> Optional[int]:
    """Extract the trailing integer slice index from ``path.stem``."""
    match = SLICE_INDEX_RE.search(path.stem)
    return int(match.group(1)) if match else None


def select_middle_sagittal(paths: Sequence[Path]) -> Optional[Tuple[Path, str]]:
    """Order sagittal DICOM files and return the middle slice labelled ``"SC"``."""
    ordered = sorted(
        paths,
        key=lambda p: (
            slice_index(p) is None,
            slice_index(p) if slice_index(p) is not None else 0,
            p.name.casefold(),
        ),
    )
    if not ordered:
        return None
    return ordered[len(ordered) // 2], "SC"


def select_axial_disc_slices(
    dicom_files: Sequence[Path],
    patient_id: str,
    patient_slices: Dict[str, int],
) -> List[Tuple[Path, str]]:
    """Select DICOM files corresponding to ``D3``, ``D4``, and ``D5`` slice indices."""
    by_slice_idx: Dict[int, Path] = {}
    for dcm_path in dicom_files:
        idx = slice_index(dcm_path)
        if idx is not None:
            by_slice_idx[idx] = dcm_path

    selected: List[Tuple[Path, str]] = []
    for disc in DISC_LEVELS:
        target_idx = patient_slices[disc]
        matched_path = by_slice_idx.get(target_idx)
        if matched_path is None:
            raise ValueError(
                f"Missing {disc} slice index {target_idx} for patient {patient_id}"
            )
        selected.append((matched_path, disc))
    return selected