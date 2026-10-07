"""Train an experiment: every (fold, seed) unit of its config, then the OOF report.

Run inside the Training Container:

    python scripts/train.py --config configs/exp/005-smoke.yaml [--limit 8 --epochs 1]

Merges the config over `configs/base.yaml` (`rsna.train.config`), trains into
`<checkpoints>/<experiment id>/` of the config's paths profile (`rsna.train.run`) and prints the
report. By default it trains data-parallel over 3 GPUs (`--gpus 0,1,2`, ranks spawned by this
script), so one GPU stays free for other users; `--gpus` names others, `--device cpu` (or one
`cuda:N`) trains in this process. The global batch (config) is fixed: the GPU count must divide
it, and the micro-batch per GPU is the largest divisor of its share not above `--max-micro-batch`,
with gradient accumulation making up the rest, so a run resumed on another GPU count trains the
same.
`--gpus`, `--device`, `--workers` (DataLoader processes per GPU) and `--max-micro-batch` change
speed, never the result; `--limit` and `--epochs` are the smoke-test overrides
(`.claude/rules/configs.md`). Progress lines (about every 30 s) and the rest of the log are
appended to `<repo>/logs/<experiment id>.log`. The pretrained encoder weights must be fetched
first (`scripts/fetch_weights.py`).

Stop cleanly with `touch <run directory>/STOP`, Ctrl-C or `docker stop`: the current step
finishes, a checkpoint is saved and the script exits 3 (a second Ctrl-C kills at once). Rerun the
same command to resume: finished units are skipped, the rest continue at the saved step. A
changed config, or `--limit` / `--epochs` differing from how a unit started, is refused (exit 1).
Exit 0 means every unit finished, which the run queue (`scripts/run_queue.py`) relies on.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.run_queue import EXIT_STOPPED
from rsna.train.config import experiment_id, load_config
from rsna.train.run import (
    INTRA_OP_THREADS,
    LOG_FORMAT,
    RunRefusedError,
    batch_plan,
    code_state,
    run_experiment,
)

DEFAULT_GPUS = 3
LOG_DIR = Path("logs")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, train, print the report. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True, help="configs/exp/NNN-slug.yaml")
    parser.add_argument("--limit", type=int, default=None, help="train and validate on this many Studies")
    parser.add_argument("--epochs", type=int, default=None, help="override the config's epochs")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--gpus",
        default=None,
        help=f"CUDA indices, e.g. 0,1,2 (default: the first {DEFAULT_GPUS}, or all if fewer)",
    )
    where.add_argument("--device", default=None, help="one device for this process, e.g. cpu or cuda:1")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes per GPU")
    parser.add_argument("--max-micro-batch", type=int, default=4, help="Studies per forward pass")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    cfg = load_config(args.config)
    try:  # before any rank is spawned
        devices = _devices(args.gpus, args.device)
        batch_plan(cfg["train"]["global_batch"], len(devices), args.max_micro_batch)
    except ValueError as error:
        parser.error(str(error))
    if len(devices) == 1:  # spawned ranks limit their own threads
        torch.set_num_threads(INTRA_OP_THREADS)
    paths = load_paths(cfg["paths_profile"], args.paths)
    run_dir = paths.checkpoints / experiment_id(args.config)
    try:
        report = run_experiment(
            cfg,
            run_dir,
            paths,
            devices,
            limit=args.limit,
            epochs=args.epochs,
            workers=args.workers,
            max_micro_batch=args.max_micro_batch,
            code=code_state(paths.repo),
            log_file=paths.repo / LOG_DIR / f"{experiment_id(args.config)}.log",
        )
    except RunRefusedError as error:
        logging.getLogger(__name__).error("refused: %s", error)
        return 1
    print(f"run directory: {run_dir}")
    if report is None:
        print("stopped; rerun the same command to resume")
        return EXIT_STOPPED
    print(json.dumps(report, indent=2))
    return 0


def _devices(gpus: str | None, device: str | None) -> list[torch.device]:
    if device is not None:
        return [torch.device(device)]
    if gpus is not None:
        indices = [int(index) for index in gpus.split(",")]
        if len(set(indices)) != len(indices):
            raise ValueError(f"--gpus {gpus} names a GPU twice")
        return [torch.device("cuda", index) for index in indices]
    if not torch.cuda.is_available():
        return [torch.device("cpu")]
    return [torch.device("cuda", index) for index in range(min(DEFAULT_GPUS, torch.cuda.device_count()))]


if __name__ == "__main__":
    sys.exit(main())
