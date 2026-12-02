"""Create a per-sample inventory of canonical MRI series folders."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Optional, Union

from .extract import DEFAULT_SERIES_PATTERNS, _classify_series


def write_series_inventory(
        root: Union[str, Path],
        output: Optional[Union[str, Path]] = None,
        *,
        series_patterns: Optional[Dict[str, str]] = None,
) -> Path:
    """Write one CSV row per sample, with each canonical series folder present.

    Args:
        root: Directory whose immediate subdirectories represent samples.
        output: Optional inventory CSV destination.  The default is
            ``sample_series_folders.csv`` under ``root``.
        series_patterns: Optional canonical-name to regex mapping.  The default
            MRI series catalog is used when omitted.

    Returns:
        The resolved path of the written inventory CSV.

    Raises:
        NotADirectoryError: If ``root`` is not an existing directory.

    Notes:
        Folder cells contain actual directory names.  Additional directories
        are retained in ``other_folders`` rather than silently omitted.
    """
    source = Path(root).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)

    catalog = series_patterns or DEFAULT_SERIES_PATTERNS
    compiled = {
        name: re.compile(pattern, re.IGNORECASE)
        for name, pattern in catalog.items()
    }
    columns = list(catalog)
    target = (
        Path(output).expanduser().resolve()
        if output is not None
        else source / "sample_series_folders.csv"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    header = ["sample_id", *columns, "other_folders"]

    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        for sample in sorted(path for path in source.iterdir() if path.is_dir()):
            row = {name: "" for name in header}
            row["sample_id"] = sample.name
            extras = []
            for folder in sorted(path for path in sample.iterdir() if path.is_dir()):
                series = _classify_series(folder.name, compiled)
                if series is None:
                    extras.append(folder.name)
                elif row[series]:
                    row[series] += ";" + folder.name
                else:
                    row[series] = folder.name
            row["other_folders"] = ";".join(extras)
            writer.writerow(row)
    return target
