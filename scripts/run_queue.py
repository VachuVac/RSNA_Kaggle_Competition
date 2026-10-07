r"""Run the queue: the one command that resumes planned runs after a stop, crash or reboot.

Run on the host (Windows), in the Prep Env, with Docker Desktop running (the repo is the
`windows` profile's `repo` in `configs/paths.yaml`; a relative `--queue` is resolved against it):

    conda activate D:\Vachuskuv_pruser\envs\rsna-prep
    python scripts/run_queue.py                                # configs/queue/main.yaml
    python scripts/run_queue.py --queue configs/queue/smoke.yaml

Each job is one `docker compose run` of the `train` or `label` service (`rsna.run_queue`): a
training job refills the RAM Cache, then resumes `scripts/train.py` on GPUs 1–3 at its saved step;
a labelling job resumes `scripts/derive_labels.py` per batch on GPU 3. Finished jobs are skipped.
Progress and failures go to `logs/queue-<name>.log` and the console, and the finished jobs to
`logs/queue-<name>.state.json`. Nothing starts on its own after a reboot: rerun this command.

Stop with `touch checkpoints/<experiment id>/STOP` (training), `docker stop rsna-queue-job` or
Ctrl-C: the current job saves and exits, and the queue stops after it. Exits 0 when every job
finished, 3 when the queue stopped, 1 when a job failed (the message names its log), 2 when the
queue file is malformed.
"""

import argparse
import logging
import sys
from pathlib import Path

from rsna.config import DEFAULT_PATHS_YAML, load_paths
from rsna.run_queue import EXIT_STOPPED, launch_job, load_queue, run_queue

DEFAULT_QUEUE = Path("configs/queue/main.yaml")
EXIT_CODES = {"finished": 0, "stopped": EXIT_STOPPED, "failed": 1}


def main(argv: list[str] | None = None) -> int:
    """Load the queue, run what is unfinished. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE, help=f"default: {DEFAULT_QUEUE}")
    parser.add_argument("--profile", default=None, help="paths profile (default: $RSNA_ENV or windows)")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS_YAML, help="paths YAML (tests only)")
    args = parser.parse_args(argv)

    repo = load_paths(args.profile, args.paths).repo
    queue = args.queue if args.queue.is_absolute() else repo / args.queue
    try:
        jobs = load_queue(queue, repo)
    except (FileNotFoundError, TypeError, ValueError) as error:
        print(f"{args.queue}: {error}", file=sys.stderr)
        return 2
    name = queue.stem
    log = _logger(repo / "logs" / f"queue-{name}.log")
    log.info("run_queue.py %s: %d jobs", args.queue.as_posix(), len(jobs))
    result = run_queue(
        jobs,
        state_file=repo / "logs" / f"queue-{name}.state.json",
        launch=lambda job: launch_job(job, repo),
        log=log,
    )
    return EXIT_CODES[result.status]


def _logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf8"), logging.StreamHandler()],
    )
    return logging.getLogger("run_queue")


if __name__ == "__main__":
    sys.exit(main())
