"""DICOM reading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pydicom


def read_dicom_header(path: Path) -> Any:
    """Read DICOM metadata without decoding pixel data."""
    return pydicom.dcmread(str(path), stop_before_pixels=True)


def read_dicom(path: Path) -> Tuple[Any, np.ndarray]:
    """Read DICOM metadata and decode its pixel array."""
    dataset = pydicom.dcmread(str(path))
    return dataset, np.asarray(dataset.pixel_array)
