"""Download the competition from Kaggle into the kagglehub cache on Z:.

Refuses to run unless KAGGLEHUB_CACHE passes the guard in rsna.preprocess.download
(CLAUDE.md hard rule 5). Use scripts/download.ps1 to set the variable from configs/paths.yaml
and keep a log; run this directly only with the variable already exported.

Usage:
    python scripts/download.py --dry-run   # fetches only sample_submission.csv
    python scripts/download.py             # fetches the whole competition (~570 GB)
"""

import argparse
import os
import sys
from datetime import UTC, datetime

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

    mode = "dry run" if args.dry_run else "full download"
    # flush: the launcher merges stdout and stderr into one log, so keep them in order.
    print(f"[{_stamp()}] {mode} of {args.competition} into {download.CACHE_VAR}={cache}", flush=True)
    try:
        result = download.fetch(args.competition, dry_run=args.dry_run)
    except download.DownloadError as exc:
        print(f"[{_stamp()}] download failed: {exc}", file=sys.stderr)
        return 1
    # No size for the full download: summing it would walk the whole tree on Z: (hard rule 2).
    size = f" ({result.stat().st_size:,} bytes)" if result.is_file() else ""
    print(f"[{_stamp()}] landed at {result}{size}", flush=True)
    return 0


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


if __name__ == "__main__":
    sys.exit(main())
