"""Print the headers of Slices whose pixel data does not match the header, beside a sibling Slice.

For each target Slice (default: the two `decode_error` Slices of Cache v1, ticket 12 of milestone
4) and one sibling of the same Series (the next SOPInstanceUID in the manifest, else the previous),
prints file size, Transfer Syntax, Rows, Columns, Bits Allocated/Stored, High Bit, Pixel
Representation, Samples per Pixel, Photometric Interpretation, Number of Frames, Manufacturer,
model and software, then the PixelData length the header declares against the element's length
field and the bytes present, and a verdict. A 16-bit Slice holding exactly half its declared bytes
also gets an 8-bit and a 16-bit reading of those bytes (min, max, mean, row-to-row correlation).
Pixels are never decoded, nothing is written.

Prep Env, from the repo root on Windows (reads four Slices on Z: and the manifest's ID columns):

    python scripts/inspect_slices.py --profile windows

Training Container, against the Raw Data sample (its index doubles as a manifest):

    python scripts/inspect_slices.py --profile container --raw-root cache/raw-sample
        --manifest cache/raw-sample/index.parquet --slice STUDY SERIES SOP     (one line)

Slice paths come from `--manifest` (default `<cache>/manifest.parquet`) under `--raw-root`
(default: the profile's Raw Data); the tree is never listed. Exits 2 when there is no raw root or
no manifest, 1 when a target is not in the manifest or a file cannot be read (the others are
still printed).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from pydicom.errors import InvalidDicomError

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.raw import slice_path
from rsna.preprocess.manifest import MANIFEST_FILE
from rsna.preprocess.slice_headers import inspect_slice, sibling_sop

# The two Slices excluded as decode_error in Cache v1 (docs/experiments/002-preprocessing-pass.md).
DEFAULT_TARGETS = (
    (
        "1.2.826.0.1.3680043.8.498.34685905030370793639196564723935583035",
        "1.2.826.0.1.3680043.8.498.39396636671446532796538574315802928348",
        "1.2.826.0.1.3680043.8.498.41947538458330624797291612781685746320",
    ),
    (
        "1.2.826.0.1.3680043.8.498.37833587429731221455928642963031995680",
        "1.2.826.0.1.3680043.8.498.31160785238781353848727311763596115703",
        "1.2.826.0.1.3680043.8.498.66460523372602171398246641420761543626",
    ),
)


def main(argv: list[str] | None = None) -> int:
    """Inspect and print. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--slice",
        nargs=3,
        action="append",
        metavar=("STUDY", "SERIES", "SOP"),
        help="a target Slice by its UIDs; repeatable (default: the two decode_error Slices of Cache v1)",
    )
    parser.add_argument("--raw-root", type=Path, default=None, help="Raw Data root (default: profile raw)")
    parser.add_argument("--manifest", type=Path, default=None, help="default: <cache>/manifest.parquet")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    raw = args.raw_root or paths.raw
    manifest_path = args.manifest or paths.cache / MANIFEST_FILE
    if raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; pass --raw-root", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"{manifest_path} is missing", file=sys.stderr)
        return 2

    columns = ["split", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"]
    manifest = pd.read_parquet(manifest_path, columns=columns)
    status = 0
    for study, series, sop in args.slice or DEFAULT_TARGETS:
        rows = manifest[(manifest["SOPInstanceUID"] == sop) & (manifest["SeriesInstanceUID"] == series)]
        if rows.empty:
            print(f"== target {sop}: not in {manifest_path} for Series {series}\n", flush=True)
            status = 1
            continue
        split = rows["split"].iloc[0]
        sibling = sibling_sop(manifest, split, study, series, sop)
        for label, uid in (("target", sop), ("sibling", sibling)):
            if uid is None:
                print(f"== {label}: the Series has no other Slice\n", flush=True)
                continue
            path = slice_path(raw, split, study, series, uid)
            try:
                text = inspect_slice(path).to_text(f"{label} {split} Study {study} Series {series} SOP {uid}")
            except (OSError, ValueError, InvalidDicomError) as error:
                # Report and go on: one unreadable file must not hide the others.
                text = f"== {label} {uid}: cannot read {path}: {type(error).__name__}: {error}"
                status = 1
            print(text + "\n", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
