"""Compute the data audit from the local tables and the manifest, as Markdown.

Run in the Prep Env after scripts/build_manifest.py:

    python scripts/audit_data.py [--out docs/experiments/000-data-audit.generated.md]

Reads `train.csv`, `train_series.csv` and `test_series.csv` from the profile's `tables` and
`<cache>/manifest.parquet`; never touches Raw Data. Prints the Markdown (or writes it to
`--out` and prints the path). Exits 2 when the manifest or a table is absent.
"""

import argparse
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.audit import audit_tables
from rsna.data.tables import load_series_table, load_study_table
from rsna.preprocess import manifest as mf


def main(argv: list[str] | None = None) -> int:
    """Load, audit, print or write. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="write the Markdown here instead of stdout")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    manifest_path = paths.cache / mf.MANIFEST_FILE
    if not manifest_path.is_file():
        print(f"no manifest at {manifest_path}; run scripts/build_manifest.py first", file=sys.stderr)
        return 2
    try:
        study_table = load_study_table(paths.tables)
        series_table = load_series_table(paths.tables)
    except FileNotFoundError as exc:
        print(f"{exc}; run scripts/download_finalize.py first", file=sys.stderr)
        return 2

    markdown = audit_tables(study_table, series_table, mf.read_manifest(manifest_path)).to_markdown()
    if args.out is None:
        sys.stdout.reconfigure(encoding="utf8")
        print(markdown, end="")
    else:
        args.out.write_text(markdown, encoding="utf8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
