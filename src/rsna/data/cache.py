"""The Cache format: where a Cache version lives and how its files are written and read.

A Cache version is one directory, `<cache>/<version>/`, named from the transform parameters
(docs/adr/0008), so Caches built with different parameters sit side by side. It holds
`params.json` (the parameters, the git commit and the library versions that built it),
`series/<SeriesInstanceUID>.npy` (one `(S, H, W)` uint8 array per Series, written under a
temporary name and renamed, so an interrupted write never looks finished) and `index.parquet`
(one row per Series). Training memory-maps the arrays (`read_array`); nothing else knows the
layout. Torch-free: the Prep Env writes the Cache.
"""

import json
import os
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rsna.data.transform import TransformParams

PARAMS_FILE = "params.json"
INDEX_FILE = "index.parquet"
SERIES_DIR = "series"
ARRAY_SUFFIX = ".npy"
TMP_SUFFIX = ".tmp"
# Distributions whose versions decide the arrays' bytes (docs/adr/0008, cross-environment check).
LIBRARIES = ("numpy", "pydicom", "pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg")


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
    record = {"params": wanted, "git_commit": git_commit, "libraries": _library_versions()}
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
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + TMP_SUFFIX)
    with tmp.open("wb") as f:
        np.save(f, array)
    os.replace(tmp, target)
    return target.relative_to(directory).as_posix()


def read_array(directory: Path, series: str) -> np.ndarray:
    """One Series' array, memory-mapped read-only: `(S, H, W)` uint8."""
    return np.load(array_path(directory, series), mmap_mode="r")


def write_index(directory: Path, index: pd.DataFrame) -> None:
    """Write the Series index (one row per Series) as `directory/index.parquet`."""
    directory.mkdir(parents=True, exist_ok=True)
    index.to_parquet(directory / INDEX_FILE, index=False)


def read_index(directory: Path) -> pd.DataFrame:
    """The Series index written by `write_index`."""
    return pd.read_parquet(directory / INDEX_FILE)


def _library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"opencv": cv2.__version__}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
