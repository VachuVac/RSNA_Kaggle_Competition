"""Download the competition from Kaggle into the kagglehub cache on Z:.

Refuses to run unless KAGGLEHUB_CACHE passes the guard in rsna.preprocess.download
(CLAUDE.md hard rule 5), and refuses a full download once `windows.raw` exists. Use
scripts/download.ps1 to set the variable from configs/paths.yaml and keep a log; run this
directly only with the variable already exported.

Usage:
    python scripts/download.py --dry-run   # fetches only sample_submission.csv
    python scripts/download.py             # fetches the whole competition (~570 GB)
"""

import argparse
import os
import sys

from rsna.config import load_paths
from rsna.preprocess import download


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the guard, then download. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help=f"download only {download.DRY_RUN_FILE}")
    parser.add_argument("--competition", default=download.COMPETITION, help="Kaggle competition slug")
    args = parser.parse_args(argv)

    try:
        cache = download.resolve_kagglehub_cache(os.environ)
    except OSError as exc:
        print(f"Refusing to download: {exc}", file=sys.stderr)
        return 2

    # After download_finalize.py the tree is gone from the cache, and kagglehub would happily
    # fetch all 570 GB again: refuse unless Raw Data is genuinely absent.
    raw = load_paths("windows").raw
    if not args.dry_run and raw is not None and raw.exists():
        print(f"Refusing to download: Raw Data already exists at {raw}", file=sys.stderr)
        return 2

    mode = "dry run" if args.dry_run else "full download"
    # flush: the launcher merges stdout and stderr into one timestamped log; keep them in order.
    print(f"{mode} of {args.competition} into {download.CACHE_VAR}={cache}", flush=True)
    try:
        result = download.fetch(args.competition, dry_run=args.dry_run)
    except download.DownloadError as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    # No size for the full download: summing it would walk the whole tree on Z: (hard rule 2).
    size = f" ({result.stat().st_size:,} bytes)" if result.is_file() else ""
    print(f"landed at {result}{size}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
