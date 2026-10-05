"""Train an experiment: every (fold, seed) unit of its config, then the OOF report.

Run inside the Training Container:

    python scripts/train.py --config configs/exp/005-smoke.yaml [--limit 8 --epochs 1]

Merges the config over `configs/base.yaml` (`rsna.train.config`), trains into
`<checkpoints>/<experiment id>/` of the config's paths profile (`rsna.train.run`) on one device
and prints the report. `--limit` and `--epochs` are the smoke-test overrides
(`.claude/rules/configs.md`); `--workers` and `--max-micro-batch` change speed, never the result.
The pretrained encoder weights must be fetched first (`scripts/fetch_weights.py`).

Stop cleanly with `touch <run directory>/STOP`, Ctrl-C or `docker stop`: the current step
finishes, a checkpoint is saved and the script exits 0 (a second Ctrl-C kills at once). Rerun the
same command to resume: finished units are skipped, the rest continue at the saved step. A
changed config, or `--limit` / `--epochs` differing from how a unit started, is refused (exit 1).
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.train.config import experiment_id, load_config
from rsna.train.run import RunRefusedError, code_state, run_experiment


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, train, print the report. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/exp/NNN-slug.yaml")
    parser.add_argument("--limit", type=int, default=None, help="train and validate on this many Studies")
    parser.add_argument("--epochs", type=int, default=None, help="override the config's epochs")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--max-micro-batch", type=int, default=2, help="Studies per forward pass")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    paths = load_paths(cfg["paths_profile"], args.paths)
    run_dir = paths.checkpoints / experiment_id(args.config)
    try:
        report = run_experiment(
            cfg,
            run_dir,
            paths,
            torch.device(args.device),
            limit=args.limit,
            epochs=args.epochs,
            workers=args.workers,
            max_micro_batch=args.max_micro_batch,
            code=code_state(paths.repo),
        )
    except RunRefusedError as error:
        logging.getLogger(__name__).error("refused: %s", error)
        return 1
    print(f"run directory: {run_dir}")
    if report is None:
        print("stopped; rerun the same command to resume")
        return 0
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
