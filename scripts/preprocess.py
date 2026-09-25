"""Run the Preprocessing Pass: every Series of the manifest through the transform into the Cache.

Host Agent, Prep Env, for the full Raw Data:

    python scripts/preprocess.py [--limit N]

Container Agent, against the Raw Data sample (its index doubles as a manifest):

    python scripts/preprocess.py --profile container --raw-root cache/raw-sample \
        --manifest cache/raw-sample/index.parquet --cache-root /tmp/cache

Slice paths come from `--manifest` (default `<cache>/manifest.parquet`) under `--raw-root`
(default the profile's `raw`); nothing is enumerated. Writes `<cache-root>/<version>/` with
`params.json`, `series/<SeriesInstanceUID>.npy` and `index.parquet`, the version named from the
transform parameters (docs/adr/0008). Prints the version directory and Series per status.
Exits 2 when there is no raw root or no manifest.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data import cache
from rsna.data.transform import TransformParams
from rsna.preprocess.manifest import MANIFEST_FILE
from rsna.preprocess.preprocessing_pass import head_commit, run_pass


def main(argv: list[str] | None = None) -> int:
    """Run the pass and print a summary. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-root", type=Path, default=None, help="Raw Data root (default: profile raw)")
    parser.add_argument("--manifest", type=Path, default=None, help="default: <cache>/manifest.parquet")
    parser.add_argument("--cache-root", type=Path, default=None, help="default: the profile's cache")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N Series")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = load_paths(args.profile, args.paths)
    raw = args.raw_root or paths.raw
    manifest_path = args.manifest or paths.cache / MANIFEST_FILE
    if raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; pass --raw-root", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"{manifest_path} is missing; run scripts/build_manifest.py first", file=sys.stderr)
        return 2

    directory = run_pass(
        pd.read_parquet(manifest_path),
        raw,
        args.cache_root or paths.cache,
        TransformParams(),
        git_commit=head_commit(paths.repo),
        limit=args.limit,
    )
    print(f"wrote {directory}")
    print(cache.read_index(directory)["status"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
