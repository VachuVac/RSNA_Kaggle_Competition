"""Copy the Raw Data sample from Z: into the Cache, once. Host Agent, Prep Env only.

    python scripts/copy_raw_sample.py [--n-train 2]

Copies every Slice of the test placeholder and of the `--n-train` smallest Labelled train Studies
with at least five Series from `windows.raw` to `<cache>/raw-sample/`, in the Raw Data layout,
plus pydicom's reference files for the transfer syntaxes the Raw Data lacks (`JPEG-LL.dcm` is
downloaded by pydicom on first use, into its data directory under the user profile, ~120 KB).
Slice paths come from `<cache>/manifest.parquet` (scripts/build_manifest.py); the share is never
enumerated. Refuses to copy more than 1 GB (CLAUDE.md hard rule 1). Re-running copies only files
that are missing or of the wrong size, then rewrites `<cache>/raw-sample/index.parquet`. Prints
the sample's Studies, Slices and bytes per split, and Slices per transfer syntax.
Exits 2 when the profile has no Raw Data or the manifest is missing.
"""

import argparse
import logging
import sys
from pathlib import Path

from pydicom.data import get_testdata_file

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.raw import TRANSFER_SYNTAXES
from rsna.data.tables import labelled_studies, load_study_table
from rsna.preprocess import raw_sample as rs
from rsna.preprocess.manifest import MANIFEST_FILE, read_manifest


def main(argv: list[str] | None = None) -> int:
    """Choose, copy, index, summarise. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-train", type=int, default=2, help="Labelled train Studies to include")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    paths = load_paths(args.profile, args.paths)
    manifest_path = paths.cache / MANIFEST_FILE
    if paths.raw is None:
        print(f"profile {paths.profile!r} has no Raw Data; run this in the Prep Env", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"{manifest_path} is missing; run scripts/build_manifest.py first", file=sys.stderr)
        return 2

    manifest = read_manifest(manifest_path)
    labelled = labelled_studies(load_study_table(paths.tables))
    chosen = rs.choose_studies(manifest, labelled, n_train=args.n_train)
    references = [Path(get_testdata_file(name)) for name in rs.REFERENCE_FILES]
    plan = rs.plan_sample(manifest, chosen, paths.raw, references)

    dest = rs.sample_dir(paths.cache)
    copied = rs.copy_sample(plan, dest)
    index = rs.index_sample(plan, dest)
    rs.write_index(index, dest)

    print(f"copied {copied} of {len(plan)} files to {dest}; wrote {rs.INDEX_FILE}")
    per_split = index.groupby("split").agg(
        studies=("StudyInstanceUID", "nunique"), slices=("relpath", "size"), bytes=("size_bytes", "sum")
    )
    print(per_split.to_string())
    print(f"total {index['size_bytes'].sum() / 1e9:.3f} GB (cap {rs.MAX_SAMPLE_BYTES / 1e9:g} GB)")
    syntaxes = index["transfer_syntax"].map(lambda uid: TRANSFER_SYNTAXES.get(uid, uid))
    print(syntaxes.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
