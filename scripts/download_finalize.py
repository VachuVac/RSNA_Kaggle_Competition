"""Turn a finished kagglehub download into the Raw Data layout and a local copy of the tables.

Run once, in the Prep Env, after scripts/download.ps1 has completed without error:

    python scripts/download_finalize.py

Renames `<kagglehub_cache>/competitions/<slug>` to `windows.raw` (same share, instant),
copies the five CSVs into `windows.tables`, then opens `train.csv` from there through
the config loader and prints its row count as proof. Rerunning after success only
refreshes the table copy.
"""

import sys

import pandas as pd

from rsna.config import load_paths
from rsna.preprocess import download


def main() -> int:
    """Finalize with the `windows` profile paths. Returns the process exit code."""
    paths = load_paths("windows")
    if paths.raw is None or paths.kagglehub_cache is None:
        print("profile 'windows' must define raw and kagglehub_cache", file=sys.stderr)
        return 2
    try:
        result = download.finalize(paths.kagglehub_cache, paths.raw, paths.tables)
    except download.DownloadError as exc:
        print(f"finalize failed: {exc}", file=sys.stderr)
        return 1
    print(f"Raw Data at {result.raw} ({'renamed now' if result.renamed else 'already in place'})")
    print(f"tables copied to {result.tables}: {', '.join(download.TABLE_FILES)}")
    train = pd.read_csv(paths.tables / "train.csv")
    print(f"train.csv opens from the tables path: {len(train):,} rows, columns {list(train.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
