"""Fetch an LLM's weights once into the profile's `weights/llm/` and record what was fetched.

Run in the `label` service (needs the internet, Hugging Face Hub):

    python scripts/fetch_llm.py --model Qwen/Qwen3-32B-AWQ [--revision main] [--verify]

Resolves `--revision` to a commit, downloads that commit into `weights/llm/<org>__<name>/` and
writes `weights/llm/<org>__<name>.json` last: repo id, commit, sha256 per file and one hash over
them (`rsna.preprocess.llm.fetch_llm`). A model already recorded is not downloaded again;
an interrupted fetch resumes. `--verify` rehashes the files of a recorded model against its
record. Exits 1 when verification fails, 2 when the profile has no `weights` directory.
"""

import argparse
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.preprocess.llm import fetch_llm, llm_dir, verify_llm


def main(argv: list[str] | None = None) -> int:
    """Fetch or verify, print the record's summary. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Hugging Face repo id, e.g. openai/gpt-oss-20b")
    parser.add_argument("--revision", default="main", help="branch, tag or commit (default: main)")
    parser.add_argument("--verify", action="store_true", help="rehash a recorded model instead of fetching")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    if paths.weights is None:
        print(f"profile {paths.profile} has no weights directory", file=sys.stderr)
        return 2
    if args.verify:
        try:
            record = verify_llm(paths.weights, args.model)
        except ValueError as err:
            print(err, file=sys.stderr)
            return 1
    else:
        record = fetch_llm(args.model, paths.weights, revision=args.revision)
    print(f"model:    {record['repo_id']} @ {record['revision']}")
    size = f"{record['bytes'] / 2**30:.1f} GiB, {len(record['files'])} files"
    print(f"weights:  {llm_dir(paths.weights, args.model)} ({size})")
    print(f"hash:     {record['hash']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
