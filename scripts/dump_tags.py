"""Dump the DICOM tags of the Raw Data sample with per-tag Slice counts, as Markdown.

Run in the Training Container (the Raw Data sample is the only DICOM it can read):

    python scripts/dump_tags.py [--out docs/competition/dicom-tags.generated.md]

Reads every train and test Slice listed in `<cache>/raw-sample/index.parquet` (not the pydicom
`reference/` files) and prints the Markdown (or writes it to `--out` and prints the path).
Warns on stderr when a Slice-order or geometry tag lacks a value on some or all Slices: the
planned Slice order and geometry must then be revisited before the transform is built. Exits 2
when the sample has no index.
"""

import argparse
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.preprocess.raw_sample import INDEX_FILE, read_index, sample_dir
from rsna.preprocess.tag_dump import ORDER_GEOMETRY_TAGS, count_tags


def main(argv: list[str] | None = None) -> int:
    """Count, print or write. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="write the Markdown here instead of stdout")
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

    census = count_tags(sample, read_index(sample))
    verdicts = census.verdicts()
    for keyword in ORDER_GEOMETRY_TAGS:
        if verdicts[keyword] != "all":
            print(
                f"{keyword} is on {verdicts[keyword]} of the Slices: revisit Slice order and geometry",
                file=sys.stderr,
            )
    markdown = census.to_markdown()
    if args.out is None:
        sys.stdout.reconfigure(encoding="utf8")
        print(markdown, end="")
    else:
        args.out.write_text(markdown, encoding="utf8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
