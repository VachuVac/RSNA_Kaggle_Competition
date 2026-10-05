"""Build the Kaggle bundle: the dataset folders the Submission notebook needs.

Writes `<out>/rsna-knee-code/` (the `rsna` package, `configs/`, the Cache version's
`params.json`) and `<out>/rsna-knee-wheels/` (the DICOM decoder wheels for the Kaggle Runtime,
downloaded with pip, so it needs internet) from this checkout, and with `--experiment`
`<out>/rsna-knee-checkpoints/` (the `best` model of every run unit of those runs under the
profile's `checkpoints`) (`rsna.infer.bundle`). In the Training Container, from the repo root,
after committing:

    python scripts/build_bundle.py --experiment 006-smoke-3gpu    # Cache v1 and the smoke run

Upload each folder's zip (written beside it) as a private Kaggle dataset
(docs/experiments/004-kaggle-placeholder-run.md). The bundle records the commit; uncommitted
changes under `src/` or `configs/` mark it `-dirty` and print a warning, since that code is in no
commit.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.data.cache import version_name
from rsna.data.transform import TransformParams
from rsna.infer.bundle import (
    CHECKPOINTS_DATASET,
    CODE_DATASET,
    WHEELS_DATASET,
    build_bundle,
    build_checkpoints_bundle,
)
from rsna.preprocess.preprocessing_pass import head_commit


def main(argv: list[str] | None = None) -> int:
    """Build the bundle. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="output root (default: <repo>/bundle)")
    parser.add_argument("--version", default=version_name(TransformParams()), help="Cache version name")
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="experiment id whose checkpoints to bundle; repeat to ensemble runs (default: none)",
    )
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    out = args.out or paths.repo / "bundle"
    commit = head_commit(paths.repo)
    if commit and _dirty(paths.repo):
        commit += "-dirty"
        print("warning: uncommitted changes under src/ or configs/ go into the bundle", file=sys.stderr)

    marker = build_bundle(paths.repo, paths.cache / args.version, out, git_commit=commit)
    print(f"commit {marker['git_commit']}, Cache version {marker['cache_version']}")
    datasets = [CODE_DATASET, WHEELS_DATASET]
    if args.experiment:
        runs = [paths.checkpoints / experiment for experiment in args.experiment]
        checkpoints = build_checkpoints_bundle(runs, out)
        if checkpoints["cache_version"] != marker["cache_version"]:
            print(
                f"error: the checkpoints were trained on Cache version {checkpoints['cache_version']}, "
                f"the code bundles {marker['cache_version']}; pass --version",
                file=sys.stderr,
            )
            return 1
        for unit in checkpoints["units"]:
            print(f"  {unit['file']}: epoch {unit['epoch']}, fold-validation macro AUC {unit['cv_auc']}")
        datasets.append(CHECKPOINTS_DATASET)
    for name in datasets:
        files = [p for p in (out / name).rglob("*") if p.is_file()]
        print(f"{out / name}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
        print(f"  upload {out / name}.zip ({(out / f'{name}.zip').stat().st_size / 1e6:.1f} MB)")
    for package, pin in marker["wheels"].items():
        print(f"  {package}=={pin}")
    return 0


def _dirty(repo: Path) -> bool:
    command = ["git", "-C", str(repo), "status", "--porcelain", "--", "src", "configs"]
    return bool(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip())


if __name__ == "__main__":
    sys.exit(main())
