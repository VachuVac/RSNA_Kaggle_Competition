"""Hash every Series of the Raw Data sample after the transform, or check against committed hashes.

The cross-environment check (`rsna.preprocess.sample_hashes`): the Training Container's hashes
are committed in `env/windows-prep/raw-sample-hashes.tsv`, and the Prep Env must reproduce them
before the full Preprocessing Pass runs. In the Training Container:

    python scripts/hash_raw_sample.py --out env/windows-prep/raw-sample-hashes.tsv

In the Prep Env (Host Agent, from the repo root, after create.ps1):

    python scripts/hash_raw_sample.py --profile windows \
        --check env/windows-prep/raw-sample-hashes.tsv

Without `--out` or `--check` the hashes go to stdout. `--check` prints each differing Series and
both sides' library versions, and exits 1 on any difference. Exits 2 when the sample has no index.
"""

import argparse
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.cache import library_versions
from rsna.preprocess.raw_sample import INDEX_FILE, sample_dir
from rsna.preprocess.sample_hashes import (
    compare_hashes,
    format_hashes,
    hash_sample,
    parse_hashes,
    parse_versions,
)


def main(argv: list[str] | None = None) -> int:
    """Hash, then print, write or check. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", type=Path, default=None, help="write the hashes here instead of stdout")
    target.add_argument("--check", type=Path, default=None, help="compare with these committed hashes")
    parser.add_argument("--threads", type=int, default=8, help="Slice-reading threads per Series")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    sample = sample_dir(load_paths(args.profile, args.paths).cache)
    if not (sample / INDEX_FILE).is_file():
        print(
            f"no index at {sample / INDEX_FILE}; the Host Agent runs scripts/copy_raw_sample.py",
            file=sys.stderr,
        )
        return 2

    hashes = hash_sample(sample, threads=args.threads)
    if args.check is not None:
        committed = args.check.read_text(encoding="utf8")
        differences = compare_hashes(parse_hashes(committed), hashes)
        if not differences:
            print(f"{len(hashes)} Series identical to {args.check}")
            return 0
        print(f"{len(differences)} Series differ from {args.check}:")
        print("\n".join(differences))
        committed_versions, versions = parse_versions(committed), library_versions()
        print("\nlibrary: committed / here")
        for name in sorted(committed_versions.keys() | versions.keys()):
            print(f"  {name}: {committed_versions.get(name)} / {versions.get(name)}")
        return 1
    text = format_hashes(hashes, library_versions())
    if args.out is None:
        print(text, end="")
    else:
        args.out.write_text(text, encoding="utf8", newline="\n")
        print(f"wrote {len(hashes)} Series to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
