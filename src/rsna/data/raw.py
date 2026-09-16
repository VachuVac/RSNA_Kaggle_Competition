"""Raw Data access: Slice paths composed from identifiers, never from the filesystem.

The Raw Data tree on Z: is `<raw>/<split>_series/<Study>/<Series>/<SOP>.dcm`. This module is
the only place that layout is spelled out. Listing a Series' Slices goes through the manifest
(CLAUDE.md hard rule 2: the share is never enumerated). DICOM decoding will live here too.
"""

from pathlib import Path

import pandas as pd

SPLIT_DIRS = {"train": "train_series", "test": "test_series"}
SLICE_SUFFIX = ".dcm"


def series_dir(raw: Path | None, split: str, study: str, series: str) -> Path:
    """Directory holding the Slices of one Series.

    Raises ValueError for an unknown split or when `raw` is `None` (a profile without Raw Data,
    e.g. `container`; see docs/adr/0003).
    """
    if raw is None:
        raise ValueError("This paths profile has no Raw Data (raw is None); only windows reaches Z:")
    if split not in SPLIT_DIRS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_DIRS)}")
    return raw / SPLIT_DIRS[split] / study / series


def slice_path(raw: Path | None, split: str, study: str, series: str, sop: str) -> Path:
    """Path of one Slice's `.dcm` file. Raises ValueError for an unknown split."""
    return series_dir(raw, split, study, series) / f"{sop}{SLICE_SUFFIX}"


def slice_paths(raw: Path | None, manifest: pd.DataFrame, split: str, study: str, series: str) -> list[Path]:
    """Paths of every Slice of a Series listed in the manifest.

    `manifest` needs the columns `split`, `StudyInstanceUID`, `SeriesInstanceUID`,
    `SOPInstanceUID`. Paths are composed with `slice_path`, so the layout is spelled out once.
    Order is by SOPInstanceUID for determinism only; it is not anatomical order. Never touches
    the filesystem; a Series absent from the manifest yields an empty list.
    """
    rows = manifest[
        (manifest["split"] == split)
        & (manifest["StudyInstanceUID"] == study)
        & (manifest["SeriesInstanceUID"] == series)
    ].sort_values("SOPInstanceUID")
    return [slice_path(raw, split, study, series, sop) for sop in rows["SOPInstanceUID"]]
