"""Run queue: planned training and labelling jobs, run in order with no one watching.

A queue file (`configs/queue/<name>.yaml`) lists jobs, each a `train:` experiment config
(`scripts/train.py`) or a `label:` labeller config (`scripts/derive_labels.py`) with optional extra
`args`. The queue runs on the host, in the Prep Env, and each job is one `docker compose run` of
the `train` or `label` service on GPUs 1–3 (training `--gpus 1,2,3` after refilling the RAM Cache,
labelling on the `label` service's GPU 3), one job at a time. Recovery comes from the jobs: training
resumes at its saved step and labelling per batch when rerun, so the queue only records finished
jobs in a state file and starts at the first unfinished one. Both job scripts exit `EXIT_STOPPED`
when stopped before finishing (`STOP` file, `docker stop`, Ctrl-C); a stop or a failure stops the
queue, and nothing restarts on its own (ADR-0012).
"""

import json
import logging
import shlex
import signal
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

# Exit code of a job script (`train.py`, `derive_labels.py`) that stopped before finishing:
# resumable, not done. Defined here, not in `rsna.train`, because the Prep Env cannot import torch.
EXIT_STOPPED = 3
# `docker run`'s own exit code when Docker could not start the container.
EXIT_DOCKER_REFUSED = 125

KINDS = ("train", "label")
QUEUE_GPUS = "1,2,3"
COMPOSE = ("docker", "compose", "-f", "env/docker/compose.yaml", "run", "--rm", "-T")
# One fixed name: Docker refuses a second queue job while one runs, and `docker stop` finds it.
CONTAINER_NAME = "rsna-queue-job"
# The queue owns the GPU choice.
RESERVED_ARGS = ("--gpus", "--device")


@dataclass(frozen=True)
class Job:
    """One queue entry: `kind` is `train` or `label`, `config` a repo-relative POSIX path."""

    kind: str
    config: str
    args: tuple[str, ...]

    @property
    def key(self) -> str:
        """Identity in the state file: kind, config and arguments as one shell-quoted line."""
        return shlex.join([self.kind, self.config, *self.args])

    @property
    def log_file(self) -> str:
        """The repo-relative log the job's own script writes."""
        stem = Path(self.config).stem
        return f"logs/{stem}.log" if self.kind == "train" else f"logs/derive-labels-{stem}.log"


class JobInterrupted(KeyboardInterrupt):
    """Ctrl-C reached the queue while a job ran; `exit_code` is how the job then ended."""

    def __init__(self, exit_code: int) -> None:
        super().__init__(exit_code)
        self.exit_code = exit_code


@dataclass(frozen=True)
class QueueResult:
    """How a queue run ended: `status` is `finished`, `stopped` or `failed`."""

    status: str
    message: str


def load_queue(path: Path, repo: Path) -> list[Job]:
    """Read a queue file into its jobs, in order.

    Raises `ValueError` for an entry that is not exactly one of `train:` / `label:` (plus `args:`),
    a config missing under `repo`, `--gpus` / `--device` in `args`, or the same job twice;
    `TypeError` for an entry that is not a mapping or `args` that is not a list.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf8")) or {}
    entries = raw.get("jobs") or []
    jobs: list[Job] = []
    for number, entry in enumerate(entries, start=1):
        job = _parse_entry(entry, number)
        if not (repo / job.config).is_file():
            raise ValueError(f"job {number}: config {job.config} does not exist")
        if job in jobs:
            raise ValueError(f"job {number}: {job.key} is queued twice")
        jobs.append(job)
    return jobs


def _parse_entry(entry: object, number: int) -> Job:
    if not isinstance(entry, dict):
        raise TypeError(f"job {number}: expected a mapping with train or label, got {entry!r}")
    kinds = [kind for kind in KINDS if kind in entry]
    if len(kinds) != 1:
        raise ValueError(f"job {number}: name exactly one of train or label, got {sorted(entry)}")
    unknown = set(entry) - {kinds[0], "args"}
    if unknown:
        raise ValueError(f"job {number}: unknown keys {sorted(unknown)}")
    args = entry.get("args") or []
    if not isinstance(args, list):
        raise TypeError(f"job {number}: args must be a list, got {args!r}")
    args = tuple(str(arg) for arg in args)
    reserved = [arg for arg in args if arg.split("=")[0] in RESERVED_ARGS]
    if reserved:
        raise ValueError(f"job {number}: {reserved[0]} is set by the queue (GPUs {QUEUE_GPUS})")
    return Job(kinds[0], str(entry[kinds[0]]), args)


def job_command(job: Job) -> list[str]:
    """The host command that runs `job` in its compose service, from the repo root."""
    prefix = [*COMPOSE, "--name", CONTAINER_NAME]
    if job.kind == "train":
        train = shlex.join(
            ["python", "scripts/train.py", "--config", job.config, "--gpus", QUEUE_GPUS, *job.args]
        )
        # tini signals only bash: during the refill, the trap turns a signal into a stop (the refill
        # is idempotent); `exec` then hands signals to train.py, which saves a checkpoint.
        script = (
            f"trap 'exit {EXIT_STOPPED}' INT TERM; python scripts/copy_cache_to_ram.py & wait $! || exit $?; "
            f"exec {train}"
        )
        # PCI bus order, so GPU indices are nvidia-smi's on the host (as in the label service).
        return [
            *prefix,
            "-e",
            "CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "-e",
            "PYTHONUNBUFFERED=1",
            "train",
            "bash",
            "-c",
            script,
        ]
    return [
        *prefix, "-e", "PYTHONUNBUFFERED=1", "label",
        "python", "scripts/derive_labels.py", "--config", job.config, *job.args,
    ]  # fmt: skip


def launch_job(job: Job, repo: Path) -> int:
    """Run `job` to its end and return its exit code.

    On Ctrl-C (which the console also delivers to Docker, and Docker to the job) it waits for the
    job to save and exit, then raises `JobInterrupted` with its exit code; a second Ctrl-C stops
    waiting and raises `KeyboardInterrupt`.
    """
    process = subprocess.Popen(job_command(job), cwd=repo)
    try:
        return process.wait()
    except KeyboardInterrupt:
        raise JobInterrupted(process.wait()) from None


@contextmanager
def sigterm_as_ctrl_c() -> Iterator[None]:
    """Inside the block, SIGTERM (`docker stop`) raises `KeyboardInterrupt` like Ctrl-C does.

    For job scripts that stop on `KeyboardInterrupt` and exit `EXIT_STOPPED`. Main thread only.
    """
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_queue(
    jobs: list[Job], *, state_file: Path, launch: Callable[[Job], int], log: logging.Logger
) -> QueueResult:
    """Run every job not recorded as finished in `state_file`, in order, through `launch`.

    `launch(job)` returns the job's exit code: 0 records it as finished and moves on,
    `EXIT_STOPPED` stops the queue, any other code fails it. A `KeyboardInterrupt` from `launch`
    stops the queue, after recording the job as finished if it is a `JobInterrupted` with code 0.
    Start, skip and end of each job are logged to `log`; `state_file` (JSON) is rewritten after
    every finished job.
    """
    finished = _read_state(state_file)
    total = len(jobs)
    for number, job in enumerate(jobs, start=1):
        name = f"job {number} of {total}"
        if job.key in finished:
            log.info("%s already finished: %s", name, job.key)
            continue
        log.info("%s start: %s", name, job.key)
        try:
            code = launch(job)
        except KeyboardInterrupt as interrupt:
            if isinstance(interrupt, JobInterrupted) and interrupt.exit_code == 0:
                finished[job.key] = datetime.now(UTC).isoformat(timespec="seconds")
                _write_state(state_file, finished)
                message = f"{name} finished, then the queue was interrupted (Ctrl-C): {job.key}"
            else:
                message = f"{name} interrupted (Ctrl-C): {job.key}; rerun the queue to resume it"
            log.warning(message)
            return QueueResult("stopped", message)
        if code == EXIT_STOPPED:
            message = f"{name} stopped before finishing: {job.key}; rerun the queue to resume it"
            log.warning(message)
            return QueueResult("stopped", message)
        if code != 0:
            hint = (
                f"Docker could not start it; is {CONTAINER_NAME} left over (`docker ps -a`)?"
                if code == EXIT_DOCKER_REFUSED
                else f"see {job.log_file}."
            )
            message = (
                f"{name} failed with exit code {code}: {job.key}; {hint} "
                "The queue stopped; fix the cause and rerun it"
            )
            log.error(message)
            return QueueResult("failed", message)
        finished[job.key] = datetime.now(UTC).isoformat(timespec="seconds")
        _write_state(state_file, finished)
        log.info("%s finished: %s", name, job.key)
    message = f"queue finished: {total} jobs"
    log.info(message)
    return QueueResult("finished", message)


def _read_state(state_file: Path) -> dict[str, str]:
    if not state_file.exists():
        return {}
    return json.loads(state_file.read_text(encoding="utf8"))["finished"]


def _write_state(state_file: Path, finished: dict[str, str]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    partial = state_file.with_name(state_file.name + ".partial")
    partial.write_text(json.dumps({"finished": finished}, indent=2) + "\n", encoding="utf8")
    partial.replace(state_file)
