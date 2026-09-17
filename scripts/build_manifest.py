"""Build the Raw Data manifest once and verify it against the Series tables.

Run in the Prep Env after scripts/download_finalize.py:

    python scripts/build_manifest.py [--rebuild] [--expected-files N]

Walks `windows.raw` exactly once (the enumeration CLAUDE.md hard rule 2 allows), writes
`<cache>/manifest.parquet`, prints the elapsed time and the verification report, and exits
1 if any Series from the tables is absent on disk (2 for a configuration error). An existing
manifest is reused unless `--rebuild` is given, so re-running the verification is free.
"""

import argparse
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import load_series_table
from rsna.preprocess import manifest as mf


def main(argv: list[str] | None = None) -> int:
    """Build (or reuse), verify, print. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rebuild", action="store_true", help="walk the tree again even if one exists")
    parser.add_argument(
        "--expected-files",
        type=int,
        default=mf.EXPECTED_FILES,
        help="Slices Kaggle lists (files minus the five CSVs)",
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    # Surfaces the builder's warning about skipped non-.dcm entries.
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s"
    )  # surfaces skipped non-.dcm entries

    paths = load_paths(args.profile, args.paths)
    if paths.raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; run this in the Prep Env", file=sys.stderr)
        return 2
    manifest_path = paths.cache / mf.MANIFEST_FILE

    if manifest_path.is_file() and not args.rebuild:
        manifest = mf.read_manifest(manifest_path)
        built = datetime.fromtimestamp(manifest_path.stat().st_mtime, tz=UTC).isoformat(timespec="seconds")
        print(f"reusing {manifest_path} built {built} ({len(manifest):,} rows); pass --rebuild to walk again")
    else:
        started = time.perf_counter()
        manifest = mf.build_manifest(paths.raw)
        mf.write_manifest(manifest, manifest_path)
        print(f"walked {paths.raw}: {len(manifest):,} Slices, elapsed {time.perf_counter() - started:.1f} s")
        print(f"wrote {manifest_path}")

    report = mf.verify_manifest(manifest, load_series_table(paths.tables), args.expected_files)
    print(report.format())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
