"""DICOM-to-PNG extraction package for T1 and T2 sagittal and axial lumbar MRI series.

Provides a manifest-driven extraction pipeline powered by Polars that reads
``(patient_id, series_name)`` entries, resolves patient series folders using
relative paths, selects the middle sagittal slice (``SC``) and axial lumbar
disc slices (``D3``, ``D4``, ``D5``), writes PNG images into four canonical view
folders (``T1_TSE_SAG``, ``T1_TSE_TRA``, ``T2_TSE_SAG``, ``T2_TSE_TRA``), and
exports combined and per-series CSV manifests containing patient demographics and
DICOM UIDs.

Public Exports:
    * ``extract_from_manifest``: Main entry point for converting manifest DICOMs
      to PNGs and writing output manifests.
    * ``ImageRecord`` & ``dcm_str``: Manifest row model and DICOM attribute helper.
    * ``TARGET_FOLDERS`` & ``DISC_LEVELS``: Canonical view folder names and disc
      labels (``D3``, ``D4``, ``D5``).
    * ``read_manifest``, ``read_slice_numbers``, & ``write_records_csv``: Polars
      CSV readers and writers.
    * ``canonical_series_name``, ``find_series_dir``, ``slice_index``,
      ``select_middle_sagittal``, & ``select_axial_disc_slices``: Path and
      slice-selection utilities.

Example:
    >>> from process import extract_from_manifest
    >>> counts = extract_from_manifest(
    ...     dicom_root="01_MRI_Data",
    ...     manifest_csv="data/data_labels/valid_samples_manifest.csv",
    ...     out_dir="/data/prepared/",
    ...     slices_csv="data/data_labels/SlicesNumbers.csv",
    ... )
"""
from __future__ import annotations

from .extract import TARGET_FOLDERS, extract_from_manifest
from .io_polars import read_manifest, read_slice_numbers, write_records_csv
from .records import ImageRecord, dcm_str
from .selectors import (
    DISC_LEVELS,
    canonical_series_name,
    find_series_dir,
    select_axial_disc_slices,
    select_middle_sagittal,
    slice_index,
)

__all__ = [
    "DISC_LEVELS",
    "ImageRecord",
    "TARGET_FOLDERS",
    "canonical_series_name",
    "dcm_str",
    "extract_from_manifest",
    "find_series_dir",
    "read_manifest",
    "read_slice_numbers",
    "select_axial_disc_slices",
    "select_middle_sagittal",
    "slice_index",
    "write_records_csv",
]
