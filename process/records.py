"""DICOM extraction manifest row construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Tuple

CSV_HEADER = (
    # Keep this tuple aligned with ImageRecord fields exposed by to_dict().
    "dicom_root",
    "source",
    "filename",
    "patient_id",
    "disc_id",
    "canonical_series",
    "series_source",
    "modality",
    "rows",
    "columns",
    "pixel_spacing",
    "slice_thickness",
    "instance_number",
    "image_position_patient",
    "image_orientation_patient",
    "pixel_min",
    "pixel_max",
    "pixel_mean",
    "size_bytes",
)


def _value(dataset: Any, key: str) -> Optional[str]:
    """Format a pydicom data element for a CSV field.

    Args:
        dataset: DICOM dataset or object exposing attributes.
        key: Attribute name to read.

    Returns:
        A string value, a backslash-separated list, or ``None``.
    """
    value = getattr(dataset, key, None)
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return "\\".join(str(item) for item in value)
    return str(value)


@dataclass(frozen=True)
class ImageRecord:
    """One row in an extraction manifest.

    Attributes describe source DICOM provenance, destination naming, DICOM
    metadata, basic pixel statistics, and destination file size.
    """

    dicom_root: str
    source: str
    filename: str
    patient_id: str
    disc_id: Optional[str]
    canonical_series: str
    series_source: str
    modality: Optional[str]
    rows: Optional[str]
    columns: Optional[str]
    pixel_spacing: Optional[str]
    slice_thickness: Optional[str]
    instance_number: Optional[str]
    image_position_patient: Optional[str]
    image_orientation_patient: Optional[str]
    pixel_min: Optional[float]
    pixel_max: Optional[float]
    pixel_mean: Optional[float]
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Convert the record to a CSV-ready dictionary."""
        return asdict(self)


def build_record(
    dataset: Any,
    pixels: Any,
    *,
    dicom_root: str,
    source: str,
    canonical_series: str,
    series_source: str,
    patient_id: str,
    filename: str,
    size_bytes: int,
    disc_id: Optional[str] = None,
) -> ImageRecord:
    """Build an extraction manifest row from DICOM metadata and pixels.

    Args:
        dataset: DICOM dataset used for metadata fields.
        pixels: Decoded pixel array, or ``None`` for copy mode.
        dicom_root: Source root directory.
        source: Source path relative to ``dicom_root``.
        canonical_series: Canonical series name used for grouping.
        series_source: Name of the source series folder.
        patient_id: Derived sample or patient identifier.
        filename: Destination filename.
        size_bytes: Size of the written or copied destination file.
        disc_id: Optional selected slice identifier, such as ``0001_D3`` or
            ``0001_SL``.

    Returns:
        A frozen manifest record.
    """
    pixel_min = pixel_max = pixel_mean = None
    if pixels is not None:
        import numpy as np

        values = np.asarray(pixels)
        if values.size:
            pixel_min = float(np.min(values))
            pixel_max = float(np.max(values))
            pixel_mean = float(np.mean(values))

    return ImageRecord(
        dicom_root=dicom_root,
        source=source,
        filename=filename,
        patient_id=patient_id,
        disc_id=disc_id,
        canonical_series=canonical_series,
        series_source=series_source,
        modality=_value(dataset, "Modality"),
        rows=_value(dataset, "Rows"),
        columns=_value(dataset, "Columns"),
        pixel_spacing=_value(dataset, "PixelSpacing"),
        slice_thickness=_value(dataset, "SliceThickness"),
        instance_number=_value(dataset, "InstanceNumber"),
        image_position_patient=_value(dataset, "ImagePositionPatient"),
        image_orientation_patient=_value(dataset, "ImageOrientationPatient"),
        pixel_min=pixel_min,
        pixel_max=pixel_max,
        pixel_mean=pixel_mean,
        size_bytes=size_bytes,
    )
