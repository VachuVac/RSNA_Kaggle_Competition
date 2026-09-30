"""The Cache format: where a Cache version lives and how its files are written and read.

A Cache version is one directory, `<cache>/<version>/`, named from the transform parameters
(docs/adr/0008), so Caches built with different parameters sit side by side. It holds
`params.json` (the parameters, the git commit and the library versions that built it),
`series/<SeriesInstanceUID>.npy` (one `(S, H, W)` uint8 array per Series, written under a
temporary name and renamed, so an interrupted write never looks finished), `index.parquet`
(one row per Series), `excluded.parquet` (one row per excluded Slice) and
`records/<SeriesInstanceUID>.json` (one finished Series' index row and exclusions, written after
its array, so a resumed Preprocessing Pass knows what is done and can rebuild both tables).
Training memory-maps the arrays (`read_array`); nothing else knows the layout. Torch-free: the
Prep Env writes the Cache.
"""

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rsna.data.transform import SeriesRecord, TransformParams

PARAMS_FILE = "params.json"
INDEX_FILE = "index.parquet"
EXCLUDED_FILE = "excluded.parquet"
EXCLUDED_COLUMNS = ("SeriesInstanceUID", "SOPInstanceUID", "reason", "message")
SERIES_DIR = "series"
RECORDS_DIR = "records"
ARRAY_SUFFIX = ".npy"
RECORD_SUFFIX = ".json"
TMP_SUFFIX = ".tmp"
# Distributions whose versions decide the arrays' bytes (docs/adr/0008, cross-environment check).
LIBRARIES = (
    "numpy",
    "opencv-python-headless",
    "pydicom",
    "pylibjpeg",
    "pylibjpeg-libjpeg",
    "pylibjpeg-openjpeg",
)


def version_name(params: TransformParams) -> str:
    """Directory name of the Cache version built with `params`, e.g. `s256-mmpad-p005-995`.

    Encodes the size and the clip percentiles in tenths of a percent; `write_params` guards
    the parameters the name leaves out.
    """
    return f"s{params.size}-mmpad-p{round(params.p_low * 10):03d}-{round(params.p_high * 10):03d}"


def version_dir(cache: Path, params: TransformParams) -> Path:
    """Directory of the Cache version built with `params` under the Cache root `cache`."""
    return cache / version_name(params)


def write_params(directory: Path, params: TransformParams, git_commit: str | None) -> None:
    """Record `params`, `git_commit` and the library versions in `directory/params.json`.

    Creates `directory`. A record that already exists with the same parameters and commit is
    kept, so a rerun adds to the same version. A version is built by one commit only: code
    changes the arrays without changing `params`, so mixing commits would mix transforms.

    Raises:
        ValueError: the existing record holds different parameters (the message names them) or
            another commit.
    """
    path = directory / PARAMS_FILE
    wanted = asdict(params)
    if path.is_file():
        existing = read_params(directory)
        differing = sorted(
            k for k in wanted.keys() | existing["params"].keys() if wanted.get(k) != existing["params"].get(k)
        )
        if differing:
            raise ValueError(f"{directory} was built with other parameters: {differing}")
        if existing["git_commit"] != git_commit:
            raise ValueError(
                f"{directory} was built at commit {existing['git_commit']}, not {git_commit}; "
                "use another Cache root or remove that version"
            )
        return
    directory.mkdir(parents=True, exist_ok=True)
    record = {"params": wanted, "git_commit": git_commit, "libraries": library_versions()}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


def read_params(directory: Path) -> dict:
    """The record written by `write_params`: keys `params`, `git_commit`, `libraries`."""
    return json.loads((directory / PARAMS_FILE).read_text(encoding="utf8"))


def array_path(directory: Path, series: str) -> Path:
    """Path of one Series' array inside the Cache version `directory`."""
    return directory / SERIES_DIR / f"{series}{ARRAY_SUFFIX}"


def write_array(directory: Path, series: str, array: np.ndarray) -> str:
    """Write one Series' array atomically; returns its path relative to `directory` (POSIX).

    The bytes go to a temporary name first and are renamed into place when complete, so a
    file at `array_path` is always whole. An existing array is replaced.
    """
    target = array_path(directory, series)

    def save(tmp: Path) -> None:
        with tmp.open("wb") as f:  # a handle: np.save would append .npy to the temporary name
            np.save(f, array)

    _write_atomically(target, save)
    return target.relative_to(directory).as_posix()


def read_array(directory: Path, series: str) -> np.ndarray:
    """One Series' array, memory-mapped read-only: `(S, H, W)` uint8."""
    return np.load(array_path(directory, series), mmap_mode="r")


def write_index(directory: Path, index: pd.DataFrame) -> None:
    """Write the Series index (one row per Series) as `directory/index.parquet`, atomically."""
    _write_atomically(directory / INDEX_FILE, lambda tmp: index.to_parquet(tmp, index=False))


def read_index(directory: Path) -> pd.DataFrame:
    """The Series index written by `write_index`."""
    return pd.read_parquet(directory / INDEX_FILE)


def write_exclusions(directory: Path, excluded: pd.DataFrame) -> None:
    """Write the exclusions table (`EXCLUDED_COLUMNS`, one row per Slice) atomically."""
    table = excluded.reindex(columns=list(EXCLUDED_COLUMNS))
    _write_atomically(directory / EXCLUDED_FILE, lambda tmp: table.to_parquet(tmp, index=False))


def read_exclusions(directory: Path) -> pd.DataFrame:
    """The exclusions table written by `write_exclusions`: `EXCLUDED_COLUMNS`."""
    return pd.read_parquet(directory / EXCLUDED_FILE)


def remove_tables(directory: Path) -> None:
    """Delete the index and exclusions table, so a Cache being added to holds no stale ones."""
    for name in (INDEX_FILE, EXCLUDED_FILE):
        (directory / name).unlink(missing_ok=True)


def write_series(
    directory: Path, ids: dict[str, str], array: np.ndarray | None, record: SeriesRecord
) -> dict:
    """Write one transformed Series: its array (if any), then its record; returns its index row.

    `ids` holds `split`, `StudyInstanceUID`, `SeriesInstanceUID`. The record file
    (`records/<SeriesInstanceUID>.json`: the index row and the Series' exclusions rows) is
    written last and atomically, so its presence means the Series is finished
    (`finished_series`) and a resumed pass can rebuild both tables (`read_series_records`).
    The row holds `ids`, the `SeriesRecord` fields but `exclusions`, `array` (relative path or
    `None`) and `error` (`None`).
    """
    series = ids["SeriesInstanceUID"]
    relpath = None if array is None else write_array(directory, series, array)
    fields = asdict(record)
    exclusions = [
        {
            "SeriesInstanceUID": series,
            "SOPInstanceUID": e["sop"],
            "reason": e["reason"],
            "message": e["message"],
        }
        for e in fields.pop("exclusions")
    ]  # fmt: skip
    row = {**ids, **fields, "sop_order": list(record.sop_order), "array": relpath, "error": None}
    text = json.dumps({"row": row, "exclusions": exclusions})
    _write_atomically(_record_path(directory, series), lambda tmp: tmp.write_text(text, encoding="utf8"))
    return row


def finished_series(directory: Path) -> set[str]:
    """SeriesInstanceUIDs with a record in `directory`; temporary files are not finished Series."""
    records = directory / RECORDS_DIR
    if not records.is_dir():
        return set()
    return {p.name.removesuffix(RECORD_SUFFIX) for p in records.iterdir() if p.name.endswith(RECORD_SUFFIX)}


def read_series_records(directory: Path, series: Iterable[str]) -> tuple[list[dict], list[dict]]:
    """Index rows and exclusions rows (`EXCLUDED_COLUMNS`) of the finished `series`."""
    rows, exclusions = [], []
    for uid in series:
        record = json.loads(_record_path(directory, uid).read_text(encoding="utf8"))
        rows.append(record["row"])
        exclusions.extend(record["exclusions"])
    return rows, exclusions


def _record_path(directory: Path, series: str) -> Path:
    return directory / RECORDS_DIR / f"{series}{RECORD_SUFFIX}"


def _write_atomically(target: Path, write: Callable[[Path], object]) -> None:
    # A temporary name, then a rename: an interrupted write never leaves a file that looks whole.
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + TMP_SUFFIX)
    write(tmp)
    os.replace(tmp, target)


def library_versions() -> dict[str, str | None]:
    """Installed versions of the libraries that decide a Cache array; `None` when one is absent."""
    versions: dict[str, str | None] = {"opencv": cv2.__version__}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
