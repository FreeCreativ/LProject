"""DICOM manifest record definitions for patient demographics and UIDs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ImageRecord:
    """Immutable metadata row written to output manifests for each extracted image.

    Attributes:
        patient_id: Zero-padded four-digit patient identifier (e.g., ``"0001"``).
        disc_level: Selected slice label (``"SC"`` for sagittal middle slice,
            ``"D3"``/``"D4"``/``"D5"`` for axial disc slices, or ``None`` if unfiltered).
        patient_birth_date: DICOM ``PatientBirthDate`` string, if present.
        patient_sex: DICOM ``PatientSex`` string, if present.
        study_instance_uid: DICOM ``StudyInstanceUID``, if present.
        series_instance_uid: DICOM ``SeriesInstanceUID``, if present.
        sop_instance_uid: DICOM ``SOPInstanceUID``, if present.
        canonical_series: Normalized view folder name (e.g., ``"T2_TSE_TRA"``).
        source: Source DICOM path relative to ``dicom_root`` using POSIX separators.
        output_path: Output PNG path relative to ``out_dir`` using POSIX separators
            (e.g., ``"T2_TSE_TRA/0001_D3.png"``).
        filename: Output PNG filename (e.g., ``"0001_D3.png"``).
    """

    patient_id: str
    disc_level: Optional[str]
    patient_birth_date: Optional[str]
    patient_sex: Optional[str]
    study_instance_uid: Optional[str]
    series_instance_uid: Optional[str]
    sop_instance_uid: Optional[str]
    canonical_series: str
    source: str
    output_path: str
    filename: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the dataclass fields into a dictionary for Polars."""
        return asdict(self)


def dcm_str(dataset: Any, attr: str) -> Optional[str]:
    """Safely extract a DICOM attribute as a non-empty stripped string.

    Args:
        dataset: Parsed DICOM dataset object.
        attr: DICOM attribute name to look up on ``dataset``.

    Returns:
        Stripped string if present and non-empty; otherwise ``None``.
    """
    val = getattr(dataset, attr, None)
    if val is None:
        return None
    text = str(val).strip()
    return text or None