"""Structured results returned by preview and extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class PreviewSummary:
    """Read-only preview totals and file lists.

    Attributes:
        root: Root directory that was scanned.
        elapsed_seconds: Time spent producing the preview.
        scanned: Number of supported DICOM files examined.
        accepted: Number of files accepted by filters and series matching.
        rejected: Number of rejected files.
        patients: Number of distinct derived sample identifiers.
        series_totals: Accepted file counts grouped by canonical or source series.
        folder_to_series: Accepted file counts for each source-folder pair.
        unmatched_folders: Rejected file counts by unmatched source folder.
        rejection_reasons: Rejected file counts grouped by reason.
        samples: Sorted derived sample identifiers.
        complete_samples: Samples containing every expected canonical series.
        incomplete_samples: Samples missing at least one expected series.
        accepted_files: Paths accepted by the preview.
        rejected_files: Paths rejected by the preview.
    """

    root: Path
    elapsed_seconds: float
    scanned: int
    accepted: int
    rejected: int
    patients: int
    series_totals: Dict[str, int]
    folder_to_series: Dict[Tuple[str, str], int]
    unmatched_folders: Dict[str, int]
    rejection_reasons: Dict[str, int]
    samples: List[str]
    complete_samples: int
    incomplete_samples: int
    accepted_files: List[Path]
    rejected_files: List[Path]

    def print_report(self, max_samples_listed: int = 10) -> None:
        """Print a concise human-readable preview report.

        Args:
            max_samples_listed: Maximum number of sample IDs to display.
        """
        print(f"Root: {self.root}")
        print(
            f"Scanned: {self.scanned}  Accepted: {self.accepted}  "
            f"Rejected: {self.rejected}  Patients: {self.patients}"
        )
        print(
            f"Complete samples: {self.complete_samples}  "
            f"Incomplete samples: {self.incomplete_samples}  "
            f"Elapsed: {self.elapsed_seconds:.2f}s"
        )
        if self.series_totals:
            print("Series totals:")
            for name, count in sorted(self.series_totals.items()):
                print(f"  {name}: {count}")
        if self.rejection_reasons:
            print("Rejection reasons:")
            for reason, count in sorted(self.rejection_reasons.items()):
                print(f"  {reason}: {count}")
        if self.samples:
            shown = self.samples[:max(0, max_samples_listed)]
            print(f"Samples ({len(shown)} of {len(self.samples)}): {', '.join(shown)}")


@dataclass
class ExtractResult:
    """Summary returned after an extraction operation.

    Attributes:
        root: Source DICOM root directory.
        out_root: Destination directory.
        saved: Number of DICOMs converted to PNG.
        failed: Number of sources or validation entries that failed.
        copied: Number of DICOMs copied unchanged.
        errors: Source paths and descriptions of extraction failures.
        elapsed_seconds: Time spent performing extraction and manifests.
        series_counts: Successfully processed files grouped by canonical series.
        manifest_paths: Paths of CSV manifests written during extraction.
    """

    root: Path
    out_root: Path
    saved: int
    failed: int
    copied: int
    errors: List[Tuple[Path, str]]
    elapsed_seconds: float
    series_counts: Dict[str, int]
    manifest_paths: List[Path]
