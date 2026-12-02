"""PNG serialization for decoded DICOM pixel arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def save_png(pixels: np.ndarray, path: Path) -> None:
    """Save a pixel array as an 8-bit PNG, scaling its intensity range.

    Two- and three-dimensional numeric arrays are supported.  RGB(A)-shaped
    arrays are preserved; single-channel and other 2-D arrays are normalized
    from their minimum and maximum values to the 0--255 range.

    Args:
        pixels: NumPy pixel array to serialize.
        path: Destination PNG path.

    Raises:
        ValueError: If the array shape, dtype, or values are unsupported.
    """
    array = np.asarray(pixels)
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(f"unsupported pixel array shape: {array.shape}")
    if array.size == 0:
        raise ValueError("cannot save an empty pixel array")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"unsupported pixel array dtype: {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("pixel array contains non-finite values")

    low = float(array.min())
    high = float(array.max())
    if high > low:
        scaled = np.rint((array.astype(np.float64) - low) * (255.0 / (high - low)))
    else:
        scaled = np.zeros(array.shape, dtype=np.float64)
    image = Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
