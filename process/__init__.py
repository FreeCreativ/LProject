"""Public DICOM preview, extraction, and inventory utilities.

The package provides read-only preview operations as well as DICOM conversion,
copying, and manifest generation helpers.  Use :func:`preview` for inspection
before :func:`extract`, and :func:`write_series_inventory` for a compact view
of the series folders associated with each sample.
"""

from .extract import DEFAULT_SERIES_PATTERNS, extract, preview
from .inventory import write_series_inventory
from .results import ExtractResult, PreviewSummary

__all__ = [
    "DEFAULT_SERIES_PATTERNS",
    "ExtractResult",
    "PreviewSummary",
    "extract",
    "preview",
    "write_series_inventory",
]
