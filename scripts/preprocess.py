"""Run the Preprocessing Pass: every Series of the manifest through the transform into the Cache.

Host Agent, Prep Env, for the full Raw Data (pilot first, to choose --workers and --threads):

    python scripts/preprocess.py --limit 50 --workers 8 --threads 4
    python scripts/preprocess.py --workers 8 --threads 4

Container Agent, against the Raw Data sample (its index doubles as a manifest):

    python scripts/preprocess.py --profile container --raw-root cache/raw-sample \
        --manifest cache/raw-sample/index.parquet --cache-root /tmp/cache --workers 2

Slice paths come from `--manifest` (default `<cache>/manifest.parquet`) under `--raw-root`
(default the profile's `raw`); nothing is enumerated. Writes `<cache-root>/<version>/` with
`params.json`, `series/<SeriesInstanceUID>.npy`, `records/`, `index.parquet` and
`excluded.parquet`, the version named from the transform parameters (docs/adr/0008).
Resumable: rerun the same command after an interruption, from the same commit; Series already
in the Cache are skipped and the tables are rebuilt over all of them. Progress, throughput
(Series/s, Slices/s, MB/s) and failures are appended to `--log-file` and echoed to stderr.
Prints the version directory and Series per status. Exits 1 when more than 1 % of Series fail
(no tables are written; the log has the errors), 2 when there is no raw root or no manifest.

After the pass, verify the finished Cache version against the Series tables (the profile's
`tables`; no raw root or manifest needed):

    python scripts/preprocess.py --verify [--cache-root DIR]

Prints missing and extra Series, `ok` Series without an array, arrays whose shape or dtype
disagrees with the index, `failed` Series with their error, counts per status, exclusion reason
and order key, and kept Slices with odd geometry (another shape, no position, orientation or
PixelSpacing). Exits 1 when a Series of the tables is missing from the index or an `ok` Series'
array is absent or wrong (failed and extra Series do not count), 2 when the version has no index
(the pass has not finished) or the tables are absent.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data import cache
from rsna.data.raw import SPLIT_DIRS
from rsna.data.tables import load_series_table
from rsna.data.transform import TransformParams
from rsna.preprocess.manifest import MANIFEST_FILE
from rsna.preprocess.preprocessing_pass import PassAbortedError, head_commit, run_pass, verify_cache

log = logging.getLogger("preprocess")
LOG_FILE = Path("logs") / "preprocess.log"


def main(argv: list[str] | None = None) -> int:
    """Run the pass and print a summary. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-root", type=Path, default=None, help="Raw Data root (default: profile raw)")
    parser.add_argument("--manifest", type=Path, default=None, help="default: <cache>/manifest.parquet")
    parser.add_argument("--cache-root", type=Path, default=None, help="default: the profile's cache")
    parser.add_argument("--split", choices=sorted(SPLIT_DIRS), default=None, help="process one split only")
    parser.add_argument(
        "--limit", type=int, default=None, help="process only the first N Series not yet in the Cache"
    )
    parser.add_argument("--workers", type=int, default=8, help="worker processes, 1 = in this process")
    parser.add_argument("--threads", type=int, default=4, help="Slice-reading threads per worker")
    parser.add_argument(
        "--log-file", type=Path, default=None, help=f"appended to (default: <repo>/{LOG_FILE.as_posix()})"
    )
    parser.add_argument(
        "--verify", action="store_true", help="verify the Cache version against the Series tables; no pass"
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    cache_root = args.cache_root or paths.cache
    if args.verify:
        return _verify(cache.version_dir(cache_root, TransformParams()), paths.tables)
    _configure_logging(args.log_file or paths.repo / LOG_FILE)
    raw = args.raw_root or paths.raw
    manifest_path = args.manifest or paths.cache / MANIFEST_FILE
    if raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; pass --raw-root", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"{manifest_path} is missing; run scripts/build_manifest.py first", file=sys.stderr)
        return 2

    log.info("preprocess.py %s", " ".join(sys.argv[1:] if argv is None else argv))
    try:
        result = run_pass(
            pd.read_parquet(manifest_path),
            raw,
            cache_root,
            TransformParams(),
            git_commit=head_commit(paths.repo),
            split=args.split,
            limit=args.limit,
            workers=args.workers,
            threads=args.threads,
        )
    except PassAbortedError as error:
        log.error("aborted: %s", error)
        return 1
    print(f"wrote {result.directory}: {result.processed} processed, {result.skipped} skipped")
    print(cache.read_index(result.directory)["status"].value_counts().to_string())
    return 0


def _verify(directory: Path, tables: Path) -> int:
    try:
        report = verify_cache(directory, load_series_table(tables))
    except FileNotFoundError as error:
        print(f"cannot verify {directory}: {error}", file=sys.stderr)
        return 2
    print(report.format())
    return 0 if report.ok else 1


def _configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf8"), logging.StreamHandler()],
    )


if __name__ == "__main__":
    sys.exit(main())
