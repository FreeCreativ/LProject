"""DICOM reading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pydicom


def read_dicom_header(path: Path) -> Any:
    """Read DICOM metadata without decoding the pixel dataset.

    Args:
        path: Path to a DICOM ``.dcm`` or ``.ima`` file.

    Returns:
        The pydicom dataset with pixel data not loaded.
    """
    return pydicom.dcmread(str(path), stop_before_pixels=True)


def read_dicom(path: Path) -> Tuple[Any, np.ndarray]:
    """Read DICOM metadata and decode the pixel array.

    Args:
        path: Path to a DICOM ``.dcm`` or ``.ima`` file.

    Returns:
        A tuple containing the pydicom dataset and a NumPy pixel array.
    """
    dataset = pydicom.dcmread(str(path))
    return dataset, np.asarray(dataset.pixel_array)
