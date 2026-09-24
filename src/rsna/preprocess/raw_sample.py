"""The Raw Data sample: a few Studies of Raw Data copied once into `cache/raw-sample/`.

The only DICOM the Training Container can read (CLAUDE.md hard rule 1, its one named exception,
capped at 1 GB). It lets the container test DICOM decoding and run the Submission notebook end to
end without seeing `Z:`. It holds every Study of the 3-Study test placeholder plus a few small
Labelled train Studies, in the Raw Data layout, so `rsna.data.raw.slice_path` with the sample
directory as the root finds them. Every source path comes from the manifest; the share is never
enumerated (hard rule 2).
All 24 458 Series of the Raw Data are Explicit VR LE (every Series' first Slice probed on
2026-09-24), so the other three transfer syntaxes the competition names come from pydicom's
reference files, kept apart under `reference/`. An index parquet records every copied file with
its transfer syntax. The Host Agent builds the sample with `scripts/copy_raw_sample.py`.
"""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from rsna.data.raw import read_transfer_syntax

log = logging.getLogger(__name__)

SAMPLE_DIR = "raw-sample"
INDEX_FILE = "index.parquet"
REFERENCE_DIR = "reference"
MAX_SAMPLE_BYTES = 10**9  # CLAUDE.md hard rule 1
# pydicom test files, one per transfer syntax the Raw Data lacks: Implicit VR LE and JPEG 2000 (MR,
# bundled with pydicom), JPEG Lossless SV1 (16-bit monochrome NM; pydicom downloads it once).
REFERENCE_FILES = ("MR_small_implicit.dcm", "JPEG-LL.dcm", "MR_small_jp2klossless.dcm")
ID_COLUMNS = ["split", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"]
PLAN_COLUMNS = ["relpath", "source", "size_bytes", *ID_COLUMNS]
INDEX_COLUMNS = ["relpath", "size_bytes", *ID_COLUMNS, "transfer_syntax"]


def sample_dir(cache: Path) -> Path:
    """Root of the Raw Data sample inside the Cache directory."""
    return cache / SAMPLE_DIR


def choose_studies(
    manifest: pd.DataFrame, labelled: set[str], n_train: int = 2, min_series: int = 5
) -> list[tuple[str, str]]:
    """`(split, StudyInstanceUID)` of the sample: every test Study, then `n_train` train Studies.

    The train Studies are the Labelled ones (`labelled` holds their UIDs) with at least
    `min_series` Series, smallest total bytes first, ties broken by UID. Test Studies come sorted
    by UID. `manifest` needs the manifest's split, Study, Series and `size_bytes` columns.
    """
    per_study = manifest.groupby(["split", "StudyInstanceUID"]).agg(
        n_series=("SeriesInstanceUID", "nunique"), size_bytes=("size_bytes", "sum")
    )
    per_study = per_study.reset_index()
    test = sorted(per_study.loc[per_study["split"] == "test", "StudyInstanceUID"])
    train = per_study[
        (per_study["split"] == "train")
        & per_study["StudyInstanceUID"].isin(labelled)
        & (per_study["n_series"] >= min_series)
    ].sort_values(["size_bytes", "StudyInstanceUID"])
    chosen_train = train["StudyInstanceUID"].head(n_train)
    return [("test", s) for s in test] + [("train", s) for s in chosen_train]


def plan_sample(
    manifest: pd.DataFrame, studies: list[tuple[str, str]], raw: Path, references: list[Path]
) -> pd.DataFrame:
    """What to copy: one row per file, with `PLAN_COLUMNS`.

    Every Slice of `studies` keeps its manifest `relpath` and is read from `raw / relpath`. Each
    reference file lands at `reference/<name>` with split `reference` and no identifiers; its size
    comes from a local `stat`. Touches no share path.
    """
    wanted = pd.DataFrame(studies, columns=["split", "StudyInstanceUID"])
    slices = manifest.merge(wanted, on=["split", "StudyInstanceUID"])
    slices = slices.assign(source=[str(raw / relpath) for relpath in slices["relpath"]])
    reference = pd.DataFrame(
        {
            "relpath": [f"{REFERENCE_DIR}/{path.name}" for path in references],
            "source": [str(path) for path in references],
            "size_bytes": [path.stat().st_size for path in references],
            "split": REFERENCE_DIR,
        }
    )
    plan = pd.concat([slices, reference], ignore_index=True)
    plan = plan.reindex(columns=PLAN_COLUMNS)
    plan["size_bytes"] = plan["size_bytes"].astype("int64")
    return plan


def copy_sample(plan: pd.DataFrame, dest: Path, max_bytes: int = MAX_SAMPLE_BYTES, workers: int = 16) -> int:
    """Copy every planned file to `dest / relpath`; returns how many files were copied.

    Idempotent: a file already at its destination with the planned size is skipped, a file of any
    other size is copied again. `workers` threads copy in parallel (the share is latency-bound).

    Raises:
        ValueError: the planned files total more than `max_bytes`; nothing is copied.
    """
    total = int(plan["size_bytes"].sum())
    if total > max_bytes:
        raise ValueError(f"Raw Data sample would be {total:,} bytes, over the cap of {max_bytes:,}")
    todo = [
        (Path(source), dest / relpath)
        for source, relpath, size in zip(plan["source"], plan["relpath"], plan["size_bytes"], strict=True)
        if not _has_size(dest / relpath, size)
    ]
    for _, target in todo:
        target.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda pair: shutil.copyfile(*pair), todo))
    log.info("copied %d of %d files (%s bytes planned) to %s", len(todo), len(plan), f"{total:,}", dest)
    return len(todo)


def index_sample(plan: pd.DataFrame, dest: Path) -> pd.DataFrame:
    """The sample's index: the plan without `source`, plus each copy's `transfer_syntax` (UID).

    Reads the file meta of every file under `dest`, so run it after `copy_sample`.
    """
    index = plan.drop(columns="source").reset_index(drop=True)
    index["transfer_syntax"] = [read_transfer_syntax(dest / relpath) for relpath in index["relpath"]]
    return index[INDEX_COLUMNS]


def write_index(index: pd.DataFrame, dest: Path) -> None:
    """Write the index as `dest/index.parquet`, creating `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    index.to_parquet(dest / INDEX_FILE, index=False)


def read_index(dest: Path) -> pd.DataFrame:
    """The index written by `write_index`; with no index yet, an empty frame of `INDEX_COLUMNS`."""
    path = dest / INDEX_FILE
    if not path.is_file():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    return pd.read_parquet(path)


def _has_size(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size
