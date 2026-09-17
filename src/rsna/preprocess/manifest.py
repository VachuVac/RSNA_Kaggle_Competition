"""The Raw Data manifest: one enumeration of the share, persisted, and checked against the tables.

Owns the single recursive walk of the Raw Data tree that CLAUDE.md hard rule 2 permits
(`build_manifest`), the parquet file every later step reads instead of the filesystem
(`write_manifest` / `read_manifest`), and the completeness check against the Series table
(`verify_manifest`). The walk uses `os.scandir` at a fixed depth so sizes come from the
directory listing: on Windows/SMB `DirEntry.stat()` costs no extra round trip, which is
what keeps 820 k files at minutes rather than the 45 min a per-file `stat()` would take.
"""

import logging
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.raw import SLICE_SUFFIX, SPLIT_DIRS

log = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.parquet"
MANIFEST_COLUMNS = (
    "split", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "relpath", "size_bytes"
)  # fmt: skip
SERIES_KEY = ["split", "StudyInstanceUID", "SeriesInstanceUID"]
# Kaggle lists 819 640 files; five of them are the root CSVs, which are not Slices
# (verified 2026-09-17, docs/experiments/000-data-audit.md).
EXPECTED_FILES = 819_635

SeriesId = tuple[str, str, str]  # (split, StudyInstanceUID, SeriesInstanceUID)


def build_manifest(raw: Path, splits: Iterable[str] = tuple(SPLIT_DIRS)) -> pd.DataFrame:
    """Enumerate `<raw>/<split>_series/<Study>/<Series>/<SOP>.dcm` once into a manifest.

    Returns one row per Slice with `MANIFEST_COLUMNS`, sorted by the identifier columns so
    repeated builds are identical. `relpath` is POSIX-style relative to `raw`. Files without
    the `.dcm` suffix are logged and skipped; a split whose directory is absent contributes
    no rows. This is the one place the share is walked; everything else reads the result.

    Raises:
        FileNotFoundError: `raw` is not a directory.
    """
    if not raw.is_dir():
        raise FileNotFoundError(f"Raw Data root {raw} is not a directory")
    rows = list(_walk(raw, splits))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest["size_bytes"] = manifest["size_bytes"].astype("int64")
    return manifest.sort_values(list(MANIFEST_COLUMNS[:4]), kind="stable").reset_index(drop=True)


def _walk(raw: Path, splits: Iterable[str]) -> Iterator[tuple[str, str, str, str, str, int]]:
    skipped = 0
    for split in splits:
        split_dir = raw / SPLIT_DIRS[split]
        if not split_dir.is_dir():
            log.warning("split %r has no directory at %s", split, split_dir)
            continue
        for study in _subdirs(split_dir):
            for series in _subdirs(study):
                with os.scandir(series) as entries:
                    for entry in entries:
                        if not entry.is_file() or not entry.name.endswith(SLICE_SUFFIX):
                            skipped += 1
                            continue
                        sop = entry.name[: -len(SLICE_SUFFIX)]
                        relpath = f"{SPLIT_DIRS[split]}/{study.name}/{series.name}/{entry.name}"
                        yield split, study.name, series.name, sop, relpath, entry.stat().st_size
    if skipped:
        log.warning("skipped %d entries that are not .dcm files", skipped)


def _subdirs(directory: Path) -> list[Path]:
    with os.scandir(directory) as entries:
        return [Path(e.path) for e in entries if e.is_dir()]


def write_manifest(manifest: pd.DataFrame, path: Path) -> None:
    """Write the manifest as parquet, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(path, index=False)


def read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest written by `write_manifest`."""
    return pd.read_parquet(path)


@dataclass(frozen=True)
class VerificationReport:
    """Outcome of `verify_manifest`. `ok` is False only when a Series from the table is absent."""

    total_files: int
    expected_files: int
    missing_series: list[SeriesId] = field(default_factory=list)
    extra_series: list[SeriesId] = field(default_factory=list)
    studies_without_series: list[tuple[str, str]] = field(default_factory=list)
    slices_per_series: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True unless a Series listed in the table is absent on disk."""
        return not self.missing_series

    @property
    def files_match(self) -> bool:
        """True when the manifest row count equals the expected count."""
        return self.total_files == self.expected_files

    def format(self, max_listed: int = 20) -> str:
        """Human-readable report; long identifier lists are truncated to `max_listed`."""
        lines = [
            (
                f"files on disk: {self.total_files:,} (expected {self.expected_files:,}; "
                f"{'match' if self.files_match else 'MISMATCH'})"
            ),
            f"Series in table but missing on disk: {len(self.missing_series)}",
            *_listed(self.missing_series, max_listed),
            f"Series on disk but not in table: {len(self.extra_series)}",
            *_listed(self.extra_series, max_listed),
            f"Studies with zero Series on disk: {len(self.studies_without_series)}",
            *_listed(self.studies_without_series, max_listed),
            "Slices per Series: " + ", ".join(f"{k} {v:g}" for k, v in self.slices_per_series.items()),
            "verdict: " + ("OK" if self.ok else "MISSING SERIES"),
        ]
        return "\n".join(lines)


def _listed(ids: list[tuple[str, ...]], max_listed: int) -> list[str]:
    lines = ["  " + "/".join(i) for i in ids[:max_listed]]
    if len(ids) > max_listed:
        lines.append(f"  ... {len(ids) - max_listed} more")
    return lines


def verify_manifest(
    manifest: pd.DataFrame, series_table: pd.DataFrame, expected_files: int = EXPECTED_FILES
) -> VerificationReport:
    """Compare the manifest with the Series table (`load_series_table`) and count Slices.

    Both frames need the `SERIES_KEY` columns. Missing and extra Series are sorted. A Study
    counts as "without Series" when none of its Series in the table are on disk. The Slice
    count summary (min, median, p95, max) covers Series present on disk; p95 is linear
    interpolation. Pure: touches no filesystem.
    """
    on_disk = manifest[SERIES_KEY].drop_duplicates()
    in_table = series_table[SERIES_KEY].drop_duplicates()
    disk_ids = set(map(tuple, on_disk.itertuples(index=False)))
    table_ids = set(map(tuple, in_table.itertuples(index=False)))

    missing = sorted(table_ids - disk_ids)
    disk_studies = {(split, study) for split, study, _ in disk_ids}
    studies_without = sorted({(split, study) for split, study, _ in table_ids} - disk_studies)

    counts = manifest.groupby(SERIES_KEY, sort=False).size().to_numpy() if len(manifest) else np.array([0])
    summary = {
        "min": int(counts.min()),
        "median": float(np.median(counts)),
        "p95": float(np.percentile(counts, 95)),
        "max": int(counts.max()),
    }
    return VerificationReport(
        total_files=len(manifest),
        expected_files=expected_files,
        missing_series=missing,
        extra_series=sorted(disk_ids - table_ids),
        studies_without_series=studies_without,
        slices_per_series=summary,
    )
