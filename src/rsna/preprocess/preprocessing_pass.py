"""The Preprocessing Pass: every Series listed in the manifest through the transform into the Cache.

Orchestration only. Slice paths come from the manifest and are composed with
`rsna.data.raw.slice_path` under any raw root (`Z:` in the Prep Env, the Raw Data sample in the
Training Container), so the Raw Data is never enumerated (CLAUDE.md hard rule 2). Each Series
goes through `rsna.data.transform.transform_series` (docs/adr/0008) and its array and the Series
index are written through `rsna.data.cache`, into the version directory named from the
parameters. Single process for now; the entry point is `scripts/preprocess.py`.
"""

import logging
import subprocess
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from rsna.data import cache
from rsna.data.raw import SPLIT_DIRS, slice_path
from rsna.data.transform import TransformParams, transform_series
from rsna.preprocess.manifest import SERIES_KEY

log = logging.getLogger(__name__)


def run_pass(
    manifest: pd.DataFrame,
    raw: Path,
    cache_root: Path,
    params: TransformParams,
    *,
    git_commit: str | None = None,
    limit: int | None = None,
) -> Path:
    """Transform every Series of `manifest` and write its Cache version; returns the version dir.

    `manifest` needs the `SERIES_KEY` and `SOPInstanceUID` columns (the manifest, or the Raw
    Data sample's index); rows whose split is not a Raw Data split (the sample's `reference/`
    files) are ignored. Slices are read from under `raw`. Writes `params.json` (with
    `git_commit`), one array per Series and `index.parquet` into
    `cache.version_dir(cache_root, params)`. `limit` processes only the first `limit` Series in
    identifier order.

    Raises:
        ValueError: the version directory was built with other parameters.
    """
    directory = cache.version_dir(cache_root, params)
    cache.write_params(directory, params, git_commit)
    slices = manifest[manifest["split"].isin(SPLIT_DIRS)]
    groups = list(slices.groupby(SERIES_KEY, sort=True)["SOPInstanceUID"])[:limit]

    rows = []
    for n, ((split, study, series), sops) in enumerate(groups, start=1):
        paths = [slice_path(raw, split, study, series, sop) for sop in sops]
        array, record = transform_series(paths, params)
        relpath = cache.write_array(directory, series, array)
        ids = {"split": split, "StudyInstanceUID": study, "SeriesInstanceUID": series}
        rows.append({**ids, **asdict(record), "array": relpath})
        log.info("%d/%d %s/%s/%s: %d Slices", n, len(groups), split, study, series, record.n_kept)

    index = pd.DataFrame(rows)
    index["sop_order"] = index["sop_order"].map(list)
    cache.write_index(directory, index)
    return directory


def head_commit(repo: Path) -> str | None:
    """HEAD of the git checkout at `repo`, or `None` where git or the checkout is absent."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
