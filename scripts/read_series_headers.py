"""Read one header per Series into the Series header table and print the report.

For every Series in the manifest, reads the header of its first Slice (manifest order; pixel data
is never read) on a thread pool and writes `series_headers.parquet` beside the manifest: Study,
Series, split, PatientID, Laterality, BodyPartExamined, PatientPosition, ImageOrientationPatient.
Then prints the patients with more than one Study, the Laterality distribution, and per plane
how closely the image rows, the image columns and the Slice normal align with patient left-right.

Prep Env, from the repo root on Windows (Host Agent; reads 24 386 headers on Z:):

    python scripts/read_series_headers.py --profile windows

Training Container, against the Raw Data sample (its index doubles as a manifest, so the table
lands in cache/raw-sample/ and never replaces the full one):

    python scripts/read_series_headers.py --profile container --raw-root cache/raw-sample
        --manifest cache/raw-sample/index.parquet     (one line)

Slice paths come from `--manifest` (default `<cache>/manifest.parquet`) under `--raw-root`
(default: the profile's Raw Data); the tree is never listed. The plane of each Series comes from
the Series table in the profile's `tables`. Exits 2 when there is no raw root or no manifest, 1
when a Series' header could not be read (its row carries the error; the table is still written).
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import load_series_table
from rsna.preprocess.manifest import MANIFEST_FILE
from rsna.preprocess.series_headers import (
    DEFAULT_THREADS,
    HEADER_TABLE_FILE,
    ID_COLUMNS,
    read_headers,
    summarize,
    write_table,
)


def main(argv: list[str] | None = None) -> int:
    """Read, write, report. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-root", type=Path, default=None, help="Raw Data root (default: profile raw)")
    parser.add_argument("--manifest", type=Path, default=None, help="default: <cache>/manifest.parquet")
    parser.add_argument(
        "--threads", type=int, default=DEFAULT_THREADS, help="concurrent header reads (default %(default)s)"
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    paths = load_paths(args.profile, args.paths)
    raw = args.raw_root or paths.raw
    manifest_path = args.manifest or paths.cache / MANIFEST_FILE
    if raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; pass --raw-root", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"{manifest_path} is missing", file=sys.stderr)
        return 2

    series_table = load_series_table(paths.tables)
    manifest = pd.read_parquet(manifest_path, columns=ID_COLUMNS)
    start = time.perf_counter()
    table = read_headers(raw, manifest, threads=args.threads)
    seconds = time.perf_counter() - start
    out = manifest_path.parent / HEADER_TABLE_FILE
    write_table(table, out)

    report = summarize(table, series_table)
    print(f"wrote {out} ({len(table)} Series in {seconds:.0f} s, {args.threads} threads)\n")
    print(report.to_text())
    return 1 if len(report.errors) else 0


if __name__ == "__main__":
    sys.exit(main())
