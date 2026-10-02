"""Build the Labelled-only Training Target version from `train.csv` and store it in the Cache root.

Run in the Training Container or the Prep Env:

    python scripts/build_targets.py [--profile container]

Reads `train.csv` from the profile's `tables` and writes `<cache>/targets/labelled-only.parquet`
through `rsna.data.targets` (validated, atomic, immutable: rerunning with an unchanged `train.csv`
is a no-op). Prints the path, the row count and the Studies with any weight 1. Exits 2 when
`train.csv` is absent, 1 when the stored version differs from what `train.csv` now gives.
"""

import argparse
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.tables import load_study_table
from rsna.data.targets import LABELLED_ONLY, labelled_only_targets, trained_studies, write_targets


def main(argv: list[str] | None = None) -> int:
    """Build, write, print the summary. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    try:
        study_table = load_study_table(paths.tables)
    except FileNotFoundError as exc:
        print(f"{exc}; run scripts/download_finalize.py first", file=sys.stderr)
        return 2

    targets = labelled_only_targets(study_table)
    try:
        path = write_targets(targets, paths.cache, LABELLED_ONLY, study_table)
    except FileExistsError as exc:
        print(f"{exc}; train.csv changed since it was built, so name a new version", file=sys.stderr)
        return 1
    print(f"wrote {path}: {len(targets)} Studies, {len(trained_studies(targets))} with weight > 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
