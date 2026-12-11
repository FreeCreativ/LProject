"""DICOM preview and extraction pipeline with per-series grouping.

Two input modes:

* **Manifest mode** (recommended): read ``(patient_id, series_name)`` rows from
  ``data/valid_samples_manifest.csv`` and resolve each folder under ``root``.
  This is the authoritative whitelist — nothing else under ``root`` is touched.
* **Walk mode** (legacy): tree-walk ``root``, filter by regex, classify by
  parent folder. Preserved for non-manifest callers.

Every path written to disk is a POSIX string relative to a documented anchor
(see ``_cwd_relative``). Absolute paths never appear in emitted artifacts.
"""

from __future__ import annotations

import csv
import re
import shutil
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

from .dcm import read_dicom, read_dicom_header
from .patterns import PatternSet
from .png import save_png
from .records import CSV_HEADER, ImageRecord, build_record
from .results import ExtractResult, PreviewSummary
from .walk import iter_files, iter_files_with_reason

DEFAULT_SERIES_PATTERNS: Dict[str, str] = {
    "T2_TSE_SAG": r"^T2_TSE_SAG",
    "T2_TSE_TRA": r"^T2_TSE_TRA",
}

_CANONICAL_RE = re.compile(r"^(T[12]_TSE_(?:SAG|TRA))", re.IGNORECASE)


def _cwd_relative(path: Path) -> str:
    """Return ``path`` as a POSIX path relative to CWD, or ``'.'``.

    Keeps ``dicom_root`` portable: move the project anywhere, run from its
    root, and the same manifest resolves.
    """
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return "."


# ---------------------------------------------------------------------------
# Manifest reader
# ---------------------------------------------------------------------------
def _read_valid_samples_manifest(
        path: Union[str, Path],
) -> List[Tuple[str, str]]:
    """Read a ``patient_id,series_name`` CSV manifest.

    Header row is optional (detected by a non-numeric first cell). Patient IDs
    normalized to four digits. Duplicate ``(patient_id, series_name)`` pairs
    raise — they would resolve to the same folder and collide at output.
    """
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    entries: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if line_number == 1 and not row[0].strip().isdigit():
                continue
            if len(row) != 2:
                raise ValueError(
                    f"{manifest_path}:{line_number}: expected 2 columns, got {len(row)}"
                )
            patient_id = row[0].strip()
            series_name = row[1].strip()
            if not patient_id.isdigit():
                raise ValueError(
                    f"{manifest_path}:{line_number}: non-numeric patient_id {patient_id!r}"
                )
            patient_id = patient_id.zfill(4)
            if not series_name:
                raise ValueError(f"{manifest_path}:{line_number}: empty series_name")
            key = (patient_id, series_name)
            if key in seen:
                raise ValueError(f"{manifest_path}:{line_number}: duplicate {key}")
            seen.add(key)
            entries.append(key)
    return entries


def _resolve_series_folder(root: Path, patient_id: str, series_name: str) -> Path:
    """Locate a series folder under ``root`` across supported layouts."""
    direct = root / patient_id / series_name
    if direct.is_dir():
        return direct

    matches = list(root.glob(f"{patient_id}/L-SPINE_*/{series_name}"))
    if len(matches) == 1:
        return matches[0]

    matches = list(root.glob(f"{patient_id}/*/{series_name}"))
    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"no folder for {patient_id}/{series_name} under {root}"
        )
    raise RuntimeError(
        f"ambiguous {patient_id}/{series_name}: {[str(m) for m in matches]}"
    )


def _canonical_from_series_name(series_name: str) -> Optional[str]:
    m = _CANONICAL_RE.match(series_name)
    return m.group(1).upper() if m else None


# ---------------------------------------------------------------------------
# Legacy helpers (walk mode)
# ---------------------------------------------------------------------------
def _patient_id(rel_parts: Sequence[str], index: Optional[int]) -> str:
    if index is not None and 0 <= index < len(rel_parts):
        part = rel_parts[index]
        if part.isdigit():
            return part.zfill(4) if len(part) < 4 else part
        return part or "_"
    for part in rel_parts:
        if part.isdigit():
            return part.zfill(4) if len(part) < 4 else part
    return "_"


def _classify_series(folder_name: str, compiled: Dict[str, re.Pattern[str]]) -> Optional[str]:
    for canonical, pattern in compiled.items():
        if pattern.search(folder_name):
            return canonical
    return None


def _write_records_csv(path: Path, records: Sequence[ImageRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_HEADER)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_dict())


def _compiled_series(group_by_series: bool,
                     series_patterns: Optional[Dict[str, str]]
                     ) -> Optional[Dict[str, re.Pattern[str]]]:
    if not group_by_series:
        return None
    catalog = series_patterns or DEFAULT_SERIES_PATTERNS
    return {name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in catalog.items()}


def _read_slice_numbers(path: Union[str, Path]) -> Dict[str, Dict[str, int]]:
    """Read a headerless ``sample_id, D3, D4, D5`` CSV."""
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
    m = re.search(r"_(\d+)$", path.stem)
    return int(m.group(1)) if m else None


def _select_sagittal_slices(paths: Sequence[Path],
                            middle_only: bool = True
                            ) -> List[Tuple[Path, str]]:
    """Select sagittal slices.

    ``middle_only=True`` (default): one middle slice labelled ``SC``.
    ``middle_only=False``: legacy 3-region ``SL/SC/SR`` selection.
    """
    ordered = sorted(
        paths,
        key=lambda path: (
            _slice_index(path) is None,
            _slice_index(path) if _slice_index(path) is not None else 0,
            path.name.casefold(),
        ),
    )
    if not ordered:
        return []

    if middle_only:
        return [(ordered[len(ordered) // 2], "SC")]

    if len(ordered) < 3:
        return []
    labels = ("SL", "SC", "SR")
    selected: List[Tuple[Path, str]] = []
    for region, label in enumerate(labels):
        index = ((2 * region + 1) * len(ordered)) // 6
        selected.append((ordered[index], label))
    return selected


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _PlanItem:
    source: Path
    relative_source: str
    patient_id: str
    canonical_series: str
    series_source: str
    output_subdir: Path
    disc_level: Optional[str]


def _plan_from_manifest(root_path: Path,
                        manifest_csv: Union[str, Path],
                        slice_numbers: Optional[Dict[str, Dict[str, int]]]
                        ) -> Tuple[List[_PlanItem], List[Tuple[Path, str]]]:
    entries = _read_valid_samples_manifest(manifest_csv)
    plan: List[_PlanItem] = []
    errors: List[Tuple[Path, str]] = []

    for patient_id, series_name in entries:
        try:
            folder = _resolve_series_folder(root_path, patient_id, series_name)
        except (FileNotFoundError, RuntimeError) as exc:
            errors.append((Path(series_name), str(exc)))
            continue

        canonical = _canonical_from_series_name(series_name)
        if canonical is None:
            errors.append((folder, f"unrecognized series name: {series_name!r}"))
            continue

        series_files = sorted(p for p in folder.iterdir() if p.is_file())
        if not series_files:
            errors.append((folder, "series folder contains no files"))
            continue

        subdir = Path(canonical)

        if canonical.endswith("_SAG"):
            selected = _select_sagittal_slices(series_files, middle_only=True)
            if not selected:
                errors.append((folder,
                               f"empty sagittal folder for patient {patient_id!r}"))
                continue
            for source, label in selected:
                plan.append(_PlanItem(
                    source=source,
                    relative_source=str(source.relative_to(root_path)),
                    patient_id=patient_id,
                    canonical_series=canonical,
                    series_source=series_name,
                    output_subdir=subdir,
                    disc_level=label,
                ))
            continue

        if canonical.endswith("_TRA") and slice_numbers is not None:
            indices = slice_numbers.get(patient_id)
            if indices is None:
                errors.append((folder,
                               f"no slice-number row for patient {patient_id!r}"))
                continue
            found: set[str] = set()
            for source in series_files:
                idx = _slice_index(source)
                if idx is None:
                    continue
                for disc_level, selected_index in indices.items():
                    if idx == selected_index:
                        plan.append(_PlanItem(
                            source=source,
                            relative_source=str(source.relative_to(root_path)),
                            patient_id=patient_id,
                            canonical_series=canonical,
                            series_source=series_name,
                            output_subdir=subdir,
                            disc_level=disc_level,
                        ))
                        found.add(disc_level)
            missing = sorted(set(indices) - found)
            if missing:
                errors.append((folder, f"missing disc slices: {missing}"))
            continue

        for source in series_files:
            plan.append(_PlanItem(
                source=source,
                relative_source=str(source.relative_to(root_path)),
                patient_id=patient_id,
                canonical_series=canonical,
                series_source=series_name,
                output_subdir=subdir,
                disc_level=None,
            ))

    return plan, errors


def _plan_from_walk(root_path: Path,
                    patterns,
                    slice_numbers: Optional[Dict[str, Dict[str, int]]],
                    patient_id_from_path: Optional[int],
                    compiled_series: Optional[Dict[str, re.Pattern[str]]],
                    keep_rel_path: bool
                    ) -> Tuple[List[_PlanItem], List[Tuple[Path, str]]]:
    plan: List[_PlanItem] = []
    errors: List[Tuple[Path, str]] = []

    sagittal_by_folder: Dict[Path, List[Path]] = {}
    axial_plan: List[Tuple[Path, str, str, str, Optional[str]]] = []
    expected_by_folder: Dict[Path, Tuple[str, str, Dict[str, int]]] = {}
    found_by_folder: Dict[Path, set[str]] = {}

    for source in iter_files(root_path, patterns):
        relative_parts = source.relative_to(root_path).parts
        patient_id = _patient_id(relative_parts, patient_id_from_path)
        selected = (_classify_series(source.parent.name, compiled_series)
                    if compiled_series is not None else source.parent.name)

        if selected is not None and selected.endswith("_SAG"):
            sagittal_by_folder.setdefault(source.parent, []).append(source)
            continue

        if selected not in ("T1_TSE_TRA", "T2_TSE_TRA") or slice_numbers is None:
            axial_plan.append((source, patient_id,
                               selected or source.parent.name,
                               selected or source.parent.name, None))
            continue

        indices = slice_numbers.get(patient_id)
        if indices is None:
            expected_by_folder.setdefault(
                source.parent, (patient_id, selected or "", {}))
            continue

        expected_by_folder.setdefault(
            source.parent, (patient_id, selected or "", indices))
        image_index = _slice_index(source)
        if image_index is None:
            continue
        for disc_level, selected_index in indices.items():
            if image_index == selected_index:
                axial_plan.append((source, patient_id,
                                   selected or source.parent.name,
                                   source.parent.name, disc_level))
                found_by_folder.setdefault(source.parent, set()).add(disc_level)

    for folder, sources in sagittal_by_folder.items():
        pid = _patient_id(folder.relative_to(root_path).parts, patient_id_from_path)
        canonical = (_classify_series(folder.name, compiled_series)
                     if compiled_series is not None else folder.name) or folder.name
        selected = _select_sagittal_slices(sources, middle_only=True)
        if not selected:
            errors.append((folder, f"empty sagittal folder for patient {pid!r}"))
            continue
        for source, label in selected:
            plan.append(_PlanItem(
                source=source,
                relative_source=str(source.relative_to(root_path)),
                patient_id=pid,
                canonical_series=canonical,
                series_source=folder.name,
                output_subdir=_output_subdir_walk(
                    pid, folder, root_path, keep_rel_path,
                    canonical, compiled_series),
                disc_level=label,
            ))

    for folder, (pid, _, indices) in expected_by_folder.items():
        if not indices:
            errors.append((folder, f"no slice-number row for patient {pid!r}"))
            continue
        for disc_level, selected_index in indices.items():
            if disc_level not in found_by_folder.get(folder, set()):
                errors.append((folder,
                               f"missing {disc_level} slice index {selected_index}"))

    for source, pid, canonical, series_src, disc_level in axial_plan:
        plan.append(_PlanItem(
            source=source,
            relative_source=str(source.relative_to(root_path)),
            patient_id=pid,
            canonical_series=canonical,
            series_source=series_src,
            output_subdir=_output_subdir_walk(
                pid, source.parent, root_path, keep_rel_path,
                canonical, compiled_series),
            disc_level=disc_level,
        ))

    return plan, errors


def _output_subdir_walk(patient_id: str, folder: Path, root_path: Path,
                        keep_rel_path: bool, canonical: str,
                        compiled_series: Optional[Dict[str, re.Pattern[str]]]) -> Path:
    if compiled_series is not None:
        return Path(canonical)
    if keep_rel_path:
        try:
            return folder.relative_to(root_path)
        except ValueError:
            return folder
    return (Path(patient_id) / folder.name
            if patient_id != "_" else Path(folder.name))


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------
def _execute_plan(plan, output_path, root_path, mode, verbose):
    saved = copied = failed = 0
    errors: List[Tuple[Path, str]] = []
    records: List[ImageRecord] = []
    series_counts: Dict[str, int] = {}
    used: set[Path] = set()
    dicom_root_rel = _cwd_relative(root_path)

    for item in plan:
        try:
            if item.disc_level is not None:
                suffix = ".png" if mode == "dicom_png" else item.source.suffix
                destination_name = f"{item.patient_id}_{item.disc_level}{suffix}"
            else:
                destination_name = (f"{item.patient_id}_{item.source.stem}.png"
                                    if mode == "dicom_png"
                                    else f"{item.patient_id}_{item.source.name}")
            destination = output_path / item.output_subdir / destination_name

            if destination in used:
                raise ValueError(f"destination collision at {destination}")
            used.add(destination)

            if mode == "copy":
                dataset = read_dicom_header(item.source)
                pixels = None
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item.source, destination)
                copied += 1
            else:
                dataset, pixels = read_dicom(item.source)
                save_png(pixels, destination)
                saved += 1

            records.append(build_record(
                dataset, pixels,
                dicom_root=dicom_root_rel,
                source=item.relative_source,
                canonical_series=item.canonical_series,
                series_source=item.series_source,
                patient_id=item.patient_id,
                filename=destination.name,
                size_bytes=destination.stat().st_size,
                disc_id=(f"{item.patient_id}_{item.disc_level}"
                         if item.disc_level is not None else None),
            ))
            series_counts[item.canonical_series] = (
                series_counts.get(item.canonical_series, 0) + 1)
            if verbose:
                print(f"[{mode}] {item.source}  ->  {destination}")
        except Exception as exc:
            failed += 1
            errors.append((item.source, f"{type(exc).__name__}: {exc}"))
            if verbose:
                print(f"[FAIL] {item.source}  {type(exc).__name__}: {exc}")

    return saved, copied, failed, errors, records, series_counts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def preview(root, *, manifest_csv=None, folder=None,
            paths_include=(), paths_exclude=(),
            patient_id_from_path=None, group_by_series=True,
            series_patterns=None, max_samples_listed=10,
            verbose_print=True) -> PreviewSummary:
    """Scan DICOM inputs and report accepted/rejected files without writing."""
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)

    if manifest_csv is not None:
        _warn_ignored_manifest_params(
            folder=folder, paths_include=paths_include,
            paths_exclude=paths_exclude,
            patient_id_from_path=patient_id_from_path,
            group_by_series=group_by_series, series_patterns=series_patterns)

    started = time.perf_counter()
    accepted_files: List[Path] = []
    rejected_files: List[Path] = []
    rejection_reasons: Dict[str, int] = {}
    series_totals: Dict[str, int] = {}
    folder_to_series: Dict[Tuple[str, str], int] = {}
    unmatched_folders: Dict[str, int] = {}
    by_sample: Dict[str, set[str]] = {}

    if manifest_csv is not None:
        for patient_id, series_name in _read_valid_samples_manifest(manifest_csv):
            try:
                folder_path = _resolve_series_folder(root_path, patient_id, series_name)
            except (FileNotFoundError, RuntimeError) as exc:
                rejected_files.append(Path(series_name))
                rejection_reasons[str(exc)] = rejection_reasons.get(str(exc), 0) + 1
                continue
            canonical = _canonical_from_series_name(series_name)
            if canonical is None:
                rejected_files.append(folder_path)
                reason = f"unrecognized series: {series_name!r}"
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                unmatched_folders[folder_path.name] = \
                    unmatched_folders.get(folder_path.name, 0) + 1
                continue
            files = [p for p in folder_path.iterdir() if p.is_file()]
            accepted_files.extend(files)
            series_totals[canonical] = series_totals.get(canonical, 0) + len(files)
            folder_to_series[(folder_path.name, canonical)] = \
                folder_to_series.get((folder_path.name, canonical), 0) + len(files)
            by_sample.setdefault(patient_id, set()).add(canonical)
        scanned = len(accepted_files) + len(rejected_files)
    else:
        patterns = PatternSet(folder=folder, paths_include=paths_include,
                              paths_exclude=paths_exclude).compile()
        compiled_series = _compiled_series(group_by_series, series_patterns)
        scanned = 0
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
    expected = set(series_totals)
    complete = (sum(1 for seen in by_sample.values() if seen >= expected)
                if expected else 0)
    incomplete = len(by_sample) - complete if expected else 0

    summary = PreviewSummary(
        root=root_path, elapsed_seconds=elapsed, scanned=scanned,
        accepted=len(accepted_files), rejected=len(rejected_files),
        patients=len(by_sample), series_totals=series_totals,
        folder_to_series=folder_to_series, unmatched_folders=unmatched_folders,
        rejection_reasons=rejection_reasons, samples=sorted(by_sample),
        complete_samples=complete, incomplete_samples=incomplete,
        accepted_files=accepted_files, rejected_files=rejected_files,
    )
    if verbose_print:
        summary.print_report(max_samples_listed=max_samples_listed)
    return summary


def extract(root, out, *, manifest_csv=None, folder=None,
            paths_include=(), paths_exclude=(),
            patient_id_from_path=None, keep_rel_path=False,
            mode="dicom_png", group_by_series=True, series_patterns=None,
            series_manifest_name="manifest.csv",
            combined_manifest_name="manifest.csv",
            slice_numbers_csv=None, write_manifests=True,
            verbose=False) -> ExtractResult:
    """Extract DICOM files and write manifests."""
    if mode not in ("dicom_png", "copy"):
        raise ValueError(f"unsupported extraction mode: {mode!r}")

    root_path = Path(root).expanduser()
    output_path = Path(out).expanduser()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)

    if manifest_csv is not None:
        _warn_ignored_manifest_params(
            folder=folder, paths_include=paths_include,
            paths_exclude=paths_exclude,
            patient_id_from_path=patient_id_from_path,
            group_by_series=group_by_series, series_patterns=series_patterns)

    slice_numbers = (_read_slice_numbers(slice_numbers_csv)
                     if slice_numbers_csv is not None else None)
    output_path.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if manifest_csv is not None:
        plan, plan_errors = _plan_from_manifest(root_path, manifest_csv, slice_numbers)
    else:
        patterns = PatternSet(folder=folder, paths_include=paths_include,
                              paths_exclude=paths_exclude).compile()
        compiled_series = _compiled_series(group_by_series, series_patterns)
        plan, plan_errors = _plan_from_walk(
            root_path, patterns, slice_numbers, patient_id_from_path,
            compiled_series, keep_rel_path)

    saved, copied, exec_failed, exec_errors, records, series_counts = \
        _execute_plan(plan, output_path, root_path, mode, verbose)

    failed = exec_failed + len(plan_errors)
    errors = list(plan_errors) + exec_errors

    manifest_paths: List[Path] = []
    if write_manifests and records:
        for canonical in sorted(series_counts):
            series_records = [r for r in records if r.canonical_series == canonical]
            manifest = output_path / canonical / series_manifest_name
            _write_records_csv(manifest, series_records)
            manifest_paths.append(manifest)
        combined = output_path / combined_manifest_name
        _write_records_csv(combined, records)
        manifest_paths.append(combined)

    return ExtractResult(
        root=root_path, out_root=output_path, saved=saved, failed=failed,
        copied=copied, errors=errors,
        elapsed_seconds=time.perf_counter() - started,
        series_counts=series_counts, manifest_paths=manifest_paths,
    )


def _warn_ignored_manifest_params(*, folder, paths_include, paths_exclude,
                                   patient_id_from_path, group_by_series,
                                   series_patterns) -> None:
    offenders: List[str] = []
    if folder: offenders.append("folder")
    if paths_include: offenders.append("paths_include")
    if paths_exclude: offenders.append("paths_exclude")
    if patient_id_from_path is not None: offenders.append("patient_id_from_path")
    if not group_by_series: offenders.append("group_by_series=False")
    if series_patterns: offenders.append("series_patterns")
    if offenders:
        warnings.warn(
            "manifest_csv overrides walk-mode parameters "
            f"({', '.join(offenders)}); those arguments are ignored.",
            stacklevel=3,
        )