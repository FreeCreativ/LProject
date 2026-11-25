"""Structured results returned by preview and extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class PreviewSummary:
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
    root: Path
    out_root: Path
    saved: int
    failed: int
    copied: int
    errors: List[Tuple[Path, str]]
    elapsed_seconds: float
    series_counts: Dict[str, int]
    manifest_paths: List[Path]
