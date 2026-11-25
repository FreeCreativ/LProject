"""Path filtering for DICOM input files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass(frozen=True)
class CompiledPatterns:
    folder: Optional[re.Pattern[str]]
    paths_include: Tuple[re.Pattern[str], ...]
    paths_exclude: Tuple[re.Pattern[str], ...]

    def rejection_reason(self, path: Path, root: Path) -> Optional[str]:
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
    folder: Optional[str] = None
    paths_include: Tuple[str, ...] = ()
    paths_exclude: Tuple[str, ...] = ()

    def compile(self) -> CompiledPatterns:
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
