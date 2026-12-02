"""Path filtering for DICOM input files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass(frozen=True)
class CompiledPatterns:
    """Compiled regular expressions used to accept or reject DICOM files.

    Attributes:
        folder: Optional pattern matched against the immediate parent folder.
        paths_include: Patterns that must match the relative file path.
        paths_exclude: Patterns that must not match the relative file path.
    """

    folder: Optional[re.Pattern[str]]
    paths_include: Tuple[re.Pattern[str], ...]
    paths_exclude: Tuple[re.Pattern[str], ...]

    def rejection_reason(self, path: Path, root: Path) -> Optional[str]:
        """Return the first filter rejection reason for a DICOM file.

        Args:
            path: Absolute or root-relative DICOM file path.
            root: Traversal root used to derive the relative path.

        Returns:
            A human-readable rejection reason, or ``None`` when accepted.
        """
        relative = path.relative_to(root).as_posix()
        if self.folder is not None and not self.folder.search(path.parent.name):
            return "folder filter"
        if any(not pattern.search(relative) for pattern in self.paths_include):
            return "path include filter"
        if any(pattern.search(relative) for pattern in self.paths_exclude):
            return "path exclude filter"
        return None


@dataclass(frozen=True)
class PatternSet:
    """Raw path-filter configuration that can be compiled once for traversal.

    Attributes:
        folder: Optional case-insensitive regex for the parent folder name.
        paths_include: Regexes that must all match the POSIX-relative path.
        paths_exclude: Regexes that may not match the POSIX-relative path.
    """

    folder: Optional[str] = None
    paths_include: Tuple[str, ...] = ()
    paths_exclude: Tuple[str, ...] = ()

    def compile(self) -> CompiledPatterns:
        """Compile all configured regex strings.

        Returns:
            A frozen set of compiled patterns suitable for file traversal.
        """
        return CompiledPatterns(
            folder=re.compile(self.folder, re.IGNORECASE) if self.folder else None,
            paths_include=tuple(
                re.compile(pattern, re.IGNORECASE)
                for pattern in self.paths_include
            ),
            paths_exclude=tuple(
                re.compile(pattern, re.IGNORECASE)
                for pattern in self.paths_exclude
            ),
        )
