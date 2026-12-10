"""DICOM preview and extraction pipeline with per-series grouping."""

from __future__ import annotations

import csv
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

from .dcm import read_dicom, read_dicom_header
from .patterns import PatternSet
from .png import save_png
from .records import CSV_HEADER, ImageRecord, build_record
from .results import ExtractResult, PreviewSummary
from .walk import iter_files, iter_files_with_reason

DEFAULT_SERIES_PATTERNS: Dict[str, str] = {
    # "T1_TSE_SAG": r"^T1_TSE_SAG",
    # "T1_TSE_TRA": r"^T1_TSE_TRA",
    "T2_TSE_SAG": r"^T2_TSE_SAG",
    "T2_TSE_TRA": r"^T2_TSE_TRA",
}


def _patient_id(rel_parts: Sequence[str], index: Optional[int]) -> str:
    """Derive a sample ID from relative path components.

    When ``index`` is valid, that component is used if it is an identifier or
    else returned as the sample label.  Otherwise, the first numeric component
    is normalized to at least four digits and used as the sample ID.
    """
    if index is not None and 0 <= index < len(rel_parts):
        part = rel_parts[index]
        if part.isdigit():
            return part.zfill(4) if len(part) < 4 else part
        return part or "_"

    for part in rel_parts:
        if part.isdigit():
            return part.zfill(4) if len(part) < 4 else part
    return "_"


def _classify_series(
        folder_name: str, compiled: Dict[str, re.Pattern[str]]
) -> Optional[str]:
    """Return the canonical series name for a source folder.

    Args:
        folder_name: Immediate source folder name.
        compiled: Canonical names mapped to compiled regex patterns.

    Returns:
        The first matching canonical name, or ``None``.
    """
    for canonical, pattern in compiled.items():
        if pattern.search(folder_name):
            return canonical
    return None


def _write_records_csv(path: Path, records: Sequence[ImageRecord]) -> None:
    """Write manifest records to a CSV file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_HEADER)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_dict())


def _compiled_series(
        group_by_series: bool, series_patterns: Optional[Dict[str, str]]
) -> Optional[Dict[str, re.Pattern[str]]]:
    """Compile the configured series catalog, or disable grouping."""
    if not group_by_series:
        return None
    catalog = series_patterns or DEFAULT_SERIES_PATTERNS
    return {
        name: re.compile(pattern, re.IGNORECASE)
        for name, pattern in catalog.items()
    }


def _read_slice_numbers(path: Union[str, Path]) -> Dict[str, Dict[str, int]]:
    """Read a headerless sample-to-slice-index CSV.

    Args:
        path: CSV containing sample ID, D3, D4, and D5 columns.

    Returns:
        A mapping from normalized four-digit sample IDs to disc slice indices.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If columns, integers, positivity, or sample uniqueness fail.
    """
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    slice_numbers: Dict[str, Dict[str, int]] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) != 4:
                raise ValueError(
                    f"{csv_path}:{line_number}: expected 4 columns, got {len(row)}"
                )
            try:
                sample_id = str(int(row[0].strip())).zfill(4)
                indices = [int(value.strip()) for value in row[1:]]
            except ValueError as exc:
                raise ValueError(
                    f"{csv_path}:{line_number}: sample ID and slice indices "
                    "must be integers"
                ) from exc
            if any(index < 1 for index in indices):
                raise ValueError(
                    f"{csv_path}:{line_number}: slice indices must be positive"
                )
            if sample_id in slice_numbers:
                raise ValueError(
                    f"{csv_path}:{line_number}: duplicate sample ID {sample_id}"
                )
            slice_numbers[sample_id] = dict(zip(("D3", "D4", "D5"), indices))
    return slice_numbers


def _slice_index(path: Path) -> Optional[int]:
    """Extract the trailing numeric slice index from a file stem."""
    match = re.search(r"_(\d+)$", path.stem)
    return int(match.group(1)) if match else None


def _select_sagittal_slices(paths: Sequence[Path]) -> List[Tuple[Path, str]]:
    """Choose one center slice from each of three sagittal volume regions.

    Files are ordered by a trailing numeric index when available, then divided
    into three equally spaced regions. The center item in each region is
    labeled ``SL``, ``SC``, or ``SR`` in source order.

    Args:
        paths: DICOM files belonging to one sagittal series folder.

    Returns:
        Up to three selected file and label pairs. Fewer than three source
        slices cannot provide one unique slice for each region.
    """
    ordered = sorted(
        paths,
        key=lambda path: (
            _slice_index(path) is None,
            _slice_index(path) if _slice_index(path) is not None else 0,
            path.name.casefold(),
        ),
    )
    if len(ordered) < 3:
        return []

    labels = ("SL", "SC", "SR")
    selected = []
    for region, label in enumerate(labels):
        # Midpoints of the three equal regions; for 15 slices this is 3, 8, 13.
        index = ((2 * region + 1) * len(ordered)) // 6
        selected.append((ordered[index], label))
    return selected


def preview(
        root: Union[str, Path],
        *,
        folder: Optional[str] = None,
        paths_include: Tuple[str, ...] = (),
        paths_exclude: Tuple[str, ...] = (),
        patient_id_from_path: Optional[int] = None,
        group_by_series: bool = True,
        series_patterns: Optional[Dict[str, str]] = None,
        max_samples_listed: int = 10,
        verbose_print: bool = True,
) -> PreviewSummary:
    """Scan DICOM inputs and report accepted/rejected files without writing.

    Args:
        root: Directory containing DICOM files.
        folder: Optional regex matched against each immediate parent folder.
        paths_include: Regexes that must match a POSIX-relative file path.
        paths_exclude: Regexes that must not match a POSIX-relative file path.
        patient_id_from_path: Optional relative-path component index for IDs.
        group_by_series: Whether to classify files into canonical series.
        series_patterns: Optional canonical-name to regex mapping.
        max_samples_listed: Maximum sample IDs printed in the report.
        verbose_print: Whether to print the generated report.

    Returns:
        Totals, derived sample information, and accepted/rejected path lists.

    Raises:
        NotADirectoryError: If ``root`` is not an existing directory.
    """
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)

    started = time.perf_counter()
    patterns = PatternSet(
        folder=folder,
        paths_include=paths_include,
        paths_exclude=paths_exclude,
    ).compile()
    compiled_series = _compiled_series(group_by_series, series_patterns)

    scanned = 0
    accepted_files: List[Path] = []
    rejected_files: List[Path] = []
    rejection_reasons: Dict[str, int] = {}
    series_totals: Dict[str, int] = {}
    folder_to_series: Dict[Tuple[str, str], int] = {}
    unmatched_folders: Dict[str, int] = {}
    by_sample: Dict[str, set[str]] = {}

    for path, accepted, reason in iter_files_with_reason(root_path, patterns):
        scanned += 1
        if not accepted:
            rejected_files.append(path)
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            continue

        parent = path.parent.name
        if compiled_series is not None:
            canonical = _classify_series(parent, compiled_series)
            if canonical is None:
                unmatched_folders[parent] = unmatched_folders.get(parent, 0) + 1
                reason = f"unmatched series folder: {parent!r}"
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                rejected_files.append(path)
                continue
            key = (parent, canonical)
            folder_to_series[key] = folder_to_series.get(key, 0) + 1
            series_label = canonical
        else:
            series_label = parent

        series_totals[series_label] = series_totals.get(series_label, 0) + 1
        relative_parts = path.relative_to(root_path).parts
        sample = _patient_id(relative_parts, patient_id_from_path)
        by_sample.setdefault(sample, set()).add(series_label)
        accepted_files.append(path)

    elapsed = time.perf_counter() - started
    expected = set(compiled_series) if compiled_series else set()
    complete = (
        sum(1 for seen in by_sample.values() if seen >= expected) if expected else 0
    )
    incomplete = len(by_sample) - complete if expected else 0

    summary = PreviewSummary(
        root=root_path,
        elapsed_seconds=elapsed,
        scanned=scanned,
        accepted=len(accepted_files),
        rejected=len(rejected_files),
        patients=len(by_sample),
        series_totals=series_totals,
        folder_to_series=folder_to_series,
        unmatched_folders=unmatched_folders,
        rejection_reasons=rejection_reasons,
        samples=sorted(by_sample),
        complete_samples=complete,
        incomplete_samples=incomplete,
        accepted_files=accepted_files,
        rejected_files=rejected_files,
    )
    if verbose_print:
        summary.print_report(max_samples_listed=max_samples_listed)
    return summary


def extract(
        root: Union[str, Path],
        out: Union[str, Path],
        *,
        folder: Optional[str] = None,
        paths_include: Tuple[str, ...] = (),
        paths_exclude: Tuple[str, ...] = (),
        patient_id_from_path: Optional[int] = None,
        keep_rel_path: bool = False,
        mode: Literal["dicom_png", "copy"] = "dicom_png",
        group_by_series: bool = True,
        series_patterns: Optional[Dict[str, str]] = None,
        series_manifest_name: str = "manifest.csv",
        combined_manifest_name: str = "manifest.csv",
        slice_numbers_csv: Optional[Union[str, Path]] = None,
        write_manifests: bool = True,
        verbose: bool = False,
) -> ExtractResult:
    """Extract DICOM files and write manifests.

    Args:
        root: Directory containing DICOM source files.
        out: Destination directory for converted or copied outputs.
        folder: Optional regex matched against each immediate parent folder.
        paths_include: Regexes that must match a POSIX-relative file path.
        paths_exclude: Regexes that must not match a POSIX-relative file path.
        patient_id_from_path: Optional relative-path component index for IDs.
        keep_rel_path: Preserve source-relative directories when grouping is off.
        mode: ``"dicom_png"`` to convert pixels or ``"copy"`` to copy DICOM data.
        group_by_series: Whether to organize output and manifests by series.
        series_patterns: Optional canonical-name to regex mapping.
        series_manifest_name: Per-series manifest filename.
        combined_manifest_name: Combined manifest filename.
        slice_numbers_csv: Optional headerless sample/D3/D4/D5 axial slice-index
            CSV.
        write_manifests: Whether to write per-series and combined CSV manifests.
        verbose: Whether to print successful and failed source operations.

    Returns:
        Counts, elapsed time, errors, series counts, and written manifest paths.

    Raises:
        NotADirectoryError: If ``root`` is not an existing directory.
        ValueError: If ``mode`` is unsupported or the slice CSV is malformed.

    Notes:
        Three sagittal slices are selected from each recognized sagittal series
        and named with ``SL``, ``SC``, and ``SR`` suffixes. With
        ``slice_numbers_csv``, the D3/D4/D5 selections apply to T1_TSE_TRA and
        T2_TSE_TRA; other non-sagittal series retain all matching files.
    """
    if mode not in ("dicom_png", "copy"):
        raise ValueError(f"unsupported extraction mode: {mode!r}")

    root_path = Path(root).expanduser()
    output_path = Path(out).expanduser()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)
    slice_numbers = (
        _read_slice_numbers(slice_numbers_csv)
        if slice_numbers_csv is not None
        else None
    )
    output_path.mkdir(parents=True, exist_ok=True)

    patterns = PatternSet(
        folder=folder,
        paths_include=paths_include,
        paths_exclude=paths_exclude,
    ).compile()
    compiled_series = _compiled_series(group_by_series, series_patterns)
    selection_series = _compiled_series(True, series_patterns)

    saved = copied = failed = 0
    errors: List[Tuple[Path, str]] = []
    series_counts: Dict[str, int] = {}
    records: List[ImageRecord] = []
    manifest_paths: List[Path] = []
    used_destinations: set[Path] = set()
    started = time.perf_counter()

    sources = list(iter_files(root_path, patterns))
    extraction_plan: List[Tuple[Path, Optional[str]]] = []
    sagittal_by_folder: Dict[Path, List[Path]] = defaultdict(list)
    expected_by_folder: Dict[Path, Tuple[str, Dict[str, int]]] = {}
    found_by_folder: Dict[Path, set[str]] = defaultdict(set)
    for source in sources:
        relative_parts = source.relative_to(root_path).parts
        sample_id = _patient_id(relative_parts, patient_id_from_path)
        selected_series = _classify_series(source.parent.name, selection_series)
        if selected_series is not None and selected_series.endswith("_SAG"):
            sagittal_by_folder[source.parent].append(source)
            continue

        if (
            selected_series not in ("T1_TSE_TRA", "T2_TSE_TRA")
            or slice_numbers is None
        ):
            extraction_plan.append((source, None))
            continue

        assert slice_numbers is not None
        indices = slice_numbers.get(sample_id)
        if indices is None:
            expected_by_folder.setdefault(source.parent, (sample_id, {}))
            continue

        expected_by_folder.setdefault(source.parent, (sample_id, indices))
        image_index = _slice_index(source)
        if image_index is None:
            continue
        for disc_level, selected_index in indices.items():
            if image_index == selected_index:
                extraction_plan.append((source, disc_level))
                found_by_folder[source.parent].add(disc_level)

    for series_folder, series_sources in sorted(sagittal_by_folder.items()):
        selected_slices = _select_sagittal_slices(series_sources)
        if not selected_slices:
            sample_id = _patient_id(
                series_folder.relative_to(root_path).parts, patient_id_from_path
            )
            errors.append(
                (
                    series_folder,
                    f"expected at least 3 sagittal slices for sample {sample_id!r}, "
                    f"found {len(series_sources)}",
                )
            )
            failed += 1
            continue
        extraction_plan.extend(selected_slices)

    for series_folder, (sample_id, indices) in expected_by_folder.items():
        if not indices:
            errors.append(
                (series_folder, f"no slice-number row for sample {sample_id!r}")
            )
            failed += 1
            continue
        for disc_level, selected_index in indices.items():
            if disc_level not in found_by_folder[series_folder]:
                # Missing a requested disc slice is a validation failure, not
                # a reason to silently continue extraction of that folder.
                errors.append(
                    (
                        series_folder,
                        f"missing {disc_level} slice index {selected_index}",
                    )
                )
                failed += 1

    for source, disc_level in extraction_plan:
        try:
            relative_parts = source.relative_to(root_path).parts
            relative_dir = Path(*relative_parts[:-1])
            relative_source = str(source.relative_to(root_path))
            stem = source.stem
            patient_id = _patient_id(relative_parts, patient_id_from_path)

            if compiled_series is not None:
                canonical = _classify_series(source.parent.name, compiled_series)
                if canonical is None:
                    raise ValueError(
                        f"no series pattern matched parent folder "
                        f"{source.parent.name!r}"
                    )
                if disc_level is not None:
                    suffix = ".png" if mode == "dicom_png" else source.suffix
                    destination_name = f"{patient_id}_{disc_level}{suffix}"
                else:
                    destination_name = (
                        f"{patient_id}_{stem}.png"
                        if mode == "dicom_png"
                        else f"{patient_id}_{source.name}"
                    )
                destination = output_path / canonical / destination_name
            else:
                canonical = source.parent.name
                if keep_rel_path:
                    destination_dir = output_path / relative_dir
                else:
                    destination_dir = (
                        output_path / patient_id / source.parent.name
                        if patient_id != "_"
                        else output_path / source.parent.name
                    )
                if disc_level is not None:
                    suffix = ".png" if mode == "dicom_png" else source.suffix
                    destination = (
                            destination_dir / f"{patient_id}_{disc_level}{suffix}"
                    )
                else:
                    destination = (
                        destination_dir / f"{stem}.png"
                        if mode == "dicom_png"
                        else destination_dir / source.name
                    )

            if destination in used_destinations:
                raise ValueError(f"destination collision at {destination}")
            used_destinations.add(destination)

            if mode == "copy":
                dataset = read_dicom_header(source)
                pixels = None
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                copied += 1
            else:
                dataset, pixels = read_dicom(source)
                save_png(pixels, destination)
                saved += 1

            records.append(
                build_record(
                    dataset,
                    pixels,
                    dicom_root=str(root_path),
                    source=relative_source,
                    canonical_series=canonical,
                    series_source=source.parent.name,
                    patient_id=patient_id,
                    filename=destination.name,
                    size_bytes=destination.stat().st_size,
                    disc_id=(
                        f"{patient_id}_{disc_level}"
                        if disc_level is not None
                        else None
                    ),
                )
            )
            if compiled_series is not None:
                series_counts[canonical] = series_counts.get(canonical, 0) + 1
            if verbose:
                print(f"[{mode}] {source}  ->  {destination}")
        except Exception as exc:
            failed += 1
            errors.append((source, f"{type(exc).__name__}: {exc}"))
            if verbose:
                print(f"[FAIL] {source}  {type(exc).__name__}: {exc}")

    if write_manifests and records:
        if compiled_series is not None:
            for canonical in sorted(series_counts):
                series_records = [
                    record
                    for record in records
                    if record.canonical_series == canonical
                ]
                manifest = output_path / canonical / series_manifest_name
                _write_records_csv(manifest, series_records)
                manifest_paths.append(manifest)

        combined_manifest = output_path / combined_manifest_name
        _write_records_csv(combined_manifest, records)
        manifest_paths.append(combined_manifest)

    return ExtractResult(
        root=root_path,
        out_root=output_path,
        saved=saved,
        failed=failed,
        copied=copied,
        errors=errors,
        elapsed_seconds=time.perf_counter() - started,
        series_counts=series_counts,
        manifest_paths=manifest_paths,
    )
