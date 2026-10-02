"""Fetch the pretrained weights of a timm encoder once into the profile's `weights` directory.

Run inside the Training Container (needs the internet, Hugging Face Hub):

    python scripts/fetch_weights.py [--encoder convnext_tiny.in12k_ft_in1k] [--profile container]

Writes `<weights>/<encoder>.safetensors` (`rsna.models.study_model.fetch_weights`); an existing
file is kept. Training loads the encoder from that file and never downloads. Exits 2 when the
profile has no `weights` directory.
"""

import argparse
import sys
from pathlib import Path

import yaml

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.models.study_model import fetch_weights
from rsna.train.config import DEFAULT_BASE


def main(argv: list[str] | None = None) -> int:
    """Fetch, print the file. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--encoder", default=None, help="timm model name (default: configs/base.yaml's)")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    paths = load_paths(args.profile, args.paths)
    if paths.weights is None:
        print(f"profile {paths.profile} has no weights directory", file=sys.stderr)
        return 2
    encoder = args.encoder or yaml.safe_load(DEFAULT_BASE.read_text(encoding="utf8"))["model"]["encoder"]
    print(f"weights: {fetch_weights(encoder, paths.weights)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
