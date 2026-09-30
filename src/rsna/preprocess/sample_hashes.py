"""Cross-environment check: one hash per Series of the Raw Data sample, and their comparison.

The Cache is built in the Prep Env on Windows, while training and the Submission run the same
transform (`rsna.data.transform`) in the Training Container and the Kaggle Runtime. Pinned
library versions (env/windows-prep/environment.yml) make identical arrays likely; this module
measures it. `hash_sample` runs the transform over every Series of the Raw Data sample and
hashes each array, `format_hashes` / `parse_hashes` turn the result into the committed text
file and back (`parse_versions` reads the library versions it records), and `compare_hashes`
lists every Series whose outcome differs. Torch-free: the Prep Env runs it
(`scripts/hash_raw_sample.py`).
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.raw import SPLIT_DIRS, slice_path
from rsna.data.transform import TransformParams, transform_series
from rsna.preprocess.manifest import SERIES_KEY
from rsna.preprocess.raw_sample import read_index

HASH_COLUMNS = ["SeriesInstanceUID", "status", "n_kept", "sha256"]


def array_hash(array: np.ndarray) -> str:
    """SHA-256 hex digest of the shape (`S x H x W:`) followed by the C-order bytes.

    The shape is part of it, so the same pixels split into other Slices do not collide.
    """
    shape = "x".join(str(n) for n in array.shape)
    return hashlib.sha256(shape.encode("ascii") + b":" + np.ascontiguousarray(array).tobytes()).hexdigest()


def hash_sample(sample: Path, *, threads: int = 1) -> pd.DataFrame:
    """Transform every Series of the Raw Data sample at `sample` and hash each array.

    Reads the sample's index (`rsna.preprocess.raw_sample`); its `reference/` files are not
    Series and are skipped. The transform runs with `TransformParams()`, the Cache's parameters.
    Returns one row per Series with `HASH_COLUMNS`, sorted by SeriesInstanceUID: the Series
    record's status and kept-Slice count, and `array_hash` of the array (empty when the
    transform returns none). `threads` is passed to the transform and does not change the result.
    """
    params = TransformParams()
    index = read_index(sample)
    slices = index[index["split"].isin(SPLIT_DIRS)]
    rows = []
    for (split, study, series), sops in slices.groupby(SERIES_KEY)["SOPInstanceUID"]:
        paths = [slice_path(sample, split, study, series, sop) for sop in sops]
        array, record = transform_series(paths, params, threads=threads)
        rows.append([series, record.status, record.n_kept, "" if array is None else array_hash(array)])
    hashes = pd.DataFrame(rows, columns=HASH_COLUMNS).sort_values("SeriesInstanceUID")
    return hashes.reset_index(drop=True).astype({"n_kept": "int64"})


def format_hashes(hashes: pd.DataFrame, versions: dict[str, str | None]) -> str:
    """The committed text form: one `# name version` comment per library, then a TSV of `hashes`."""
    header = "".join(f"# {name} {version}\n" for name, version in versions.items())
    return header + hashes[HASH_COLUMNS].to_csv(sep="\t", index=False, lineterminator="\n")


def parse_versions(text: str) -> dict[str, str]:
    """The library versions in the comment lines `format_hashes` wrote, as `{name: version}`."""
    return dict(ln[2:].split(" ", 1) for ln in text.splitlines() if ln.startswith("# "))


def parse_hashes(text: str) -> pd.DataFrame:
    """Read what `format_hashes` wrote, ignoring the comment lines."""
    types = {"SeriesInstanceUID": str, "status": str, "sha256": str}
    hashes = pd.read_csv(io.StringIO(text), sep="\t", comment="#", dtype=types)
    return hashes.fillna({"sha256": ""}).astype({"n_kept": "int64"})[HASH_COLUMNS]


def compare_hashes(expected: pd.DataFrame, actual: pd.DataFrame) -> list[str]:
    """One line per Series whose row differs or that only one side has; empty when all match.

    Each line starts with the SeriesInstanceUID; lines are sorted by it.
    """
    merged = expected.merge(actual, on="SeriesInstanceUID", how="outer", suffixes=("_expected", "_actual"))
    differences = []
    for row in merged.sort_values("SeriesInstanceUID").itertuples(index=False):
        series = row.SeriesInstanceUID
        if pd.isna(row.status_actual):
            differences.append(f"{series} missing: expected {row.status_expected}, not produced")
        elif pd.isna(row.status_expected):
            differences.append(f"{series} extra: produced {row.status_actual}, not expected")
        else:
            got = (row.status_actual, int(row.n_kept_actual), row.sha256_actual)
            wanted = (row.status_expected, int(row.n_kept_expected), row.sha256_expected)
            if got != wanted:
                differences.append(f"{series} differs: expected {wanted}, got {got}")
    return differences
