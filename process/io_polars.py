"""Polars readers and writers for sample manifests and axial slice tables."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import polars as pl

from .records import ImageRecord


def _relative_path(raw_path: Union[str, Path]) -> Path:
    """Normalize path separators without resolving to an absolute path."""
    text = str(raw_path).replace("\\", "/")
    return Path(text)


def read_manifest(manifest_path: Union[str, Path]) -> List[Tuple[str, str]]:
    """Read and validate ``(patient_id, series_name)`` rows from a headered CSV.

    Preserves leading zeros via string schema overrides, normalizes patient IDs
    to four digits, and rejects non-numeric IDs or duplicate pairs.

    Args:
        manifest_path: Relative path to the manifest CSV with ``patient_id`` and
            ``series_name`` columns.

    Returns:
        Ordered list of unique ``(patient_id, series_name)`` tuples.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If any ``patient_id`` is non-numeric or duplicate pairs exist.
    """
    path = _relative_path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(path.as_posix())

    df = pl.read_csv(
        path,
        has_header=True,
        schema_overrides={"patient_id": pl.String, "series_name": pl.String},
        encoding="utf8-lossy",
    )
    if df.is_empty():
        return []

    cleaned = df.with_columns(
        pl.col("patient_id").str.strip_chars().str.zfill(4),
        pl.col("series_name").str.strip_chars(),
    ).filter(
        pl.col("patient_id").is_not_null()
        & (pl.col("patient_id") != "")
        & pl.col("series_name").is_not_null()
        & (pl.col("series_name") != ""),
    )

    bad_ids = cleaned.filter(~pl.col("patient_id").str.contains(r"^\d+$"))
    if bad_ids.height > 0:
        raise ValueError(
            f"Non-numeric patient_id in {path.as_posix()}: "
            f"{bad_ids['patient_id'].to_list()}",
        )

    dupes = cleaned.filter(pl.struct(["patient_id", "series_name"]).is_duplicated())
    if dupes.height > 0:
        raise ValueError(f"Duplicate entries in {path.as_posix()}: {dupes.to_dicts()}")

    return list(zip(cleaned["patient_id"].to_list(), cleaned["series_name"].to_list()))


def read_slice_numbers(slices_path: Union[str, Path]) -> Dict[str, Dict[str, int]]:
    """Read a headerless ``patient_id,D3,D4,D5`` CSV via Polars.

    Args:
        slices_path: Relative path to the headerless CSV mapping patient IDs to
            axial slice numbers for discs ``D3``, ``D4``, and ``D5``.

    Returns:
        Dictionary mapping four-digit ``patient_id`` to
        ``{"D3": int, "D4": int, "D5": int}``.

    Raises:
        FileNotFoundError: If ``slices_path`` does not exist.
        ValueError: If duplicate patient IDs appear in the file.
    """
    path = _relative_path(slices_path)
    if not path.is_file():
        raise FileNotFoundError(path.as_posix())

    df = pl.read_csv(
        path,
        has_header=False,
        schema_overrides={
            "column_0": pl.String,
            "column_1": pl.Int64,
            "column_2": pl.Int64,
            "column_3": pl.Int64,
        },
    ).rename({
        "column_0": "patient_id",
        "column_1": "D3",
        "column_2": "D4",
        "column_3": "D5",
    })

    cleaned = df.with_columns(pl.col("patient_id").str.strip_chars().str.zfill(4))

    dupes = cleaned.filter(pl.col("patient_id").is_duplicated())
    if dupes.height > 0:
        raise ValueError(
            f"Duplicate patient_id in {path.as_posix()}: "
            f"{dupes['patient_id'].to_list()}",
        )

    out: Dict[str, Dict[str, int]] = {}
    for row in cleaned.iter_rows(named=True):
        out[row["patient_id"]] = {
            "D3": row["D3"],
            "D4": row["D4"],
            "D5": row["D5"],
        }
    return out


def write_records_csv(path: Path, records: List[ImageRecord]) -> None:
    """Serialize ``ImageRecord`` rows to a CSV file using Polars.

    Args:
        path: Relative output CSV path; parent directories are created automatically.
        records: Records to write.
    """
    rel_path = _relative_path(path)
    rel_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([r.to_dict() for r in records]).write_csv(rel_path)
