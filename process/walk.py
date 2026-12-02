"""Deterministic traversal of supported DICOM files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

from process.patterns import CompiledPatterns

_DICOM_SUFFIXES = {".dcm", ".ima"}


def iter_files_with_reason(
    root: Path, patterns: CompiledPatterns
) -> Iterator[Tuple[Path, bool, str]]:
    """Traverse a root deterministically and report DICOM filter decisions.

    Args:
        root: Directory to traverse recursively.
        patterns: Compiled folder and path filters.

    Yields:
        Tuples containing the file, whether it was accepted, and a rejection
        reason (empty for accepted files).
    """
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _DICOM_SUFFIXES:
            continue
        reason = patterns.rejection_reason(path, root)
        yield path, reason is None, reason or ""


def iter_files(root: Path, patterns: CompiledPatterns) -> Iterator[Path]:
    """Yield only DICOM files accepted by the compiled filters.

    Args:
        root: Directory to traverse recursively.
        patterns: Compiled folder and path filters.

    Yields:
        Accepted DICOM file paths in deterministic sorted traversal order.
    """
    for path, accepted, _ in iter_files_with_reason(root, patterns):
        if accepted:
            yield path
