import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rsna.run_queue import (
    EXIT_STOPPED,
    Job,
    JobInterrupted,
    job_command,
    load_queue,
    run_queue,
    sigterm_as_ctrl_c,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_queue.py"
TRAIN = Job("train", "configs/exp/005-smoke.yaml", ("--limit", "8", "--epochs", "1"))
LABEL = Job("label", "configs/labels/derived-v0.yaml", ("--studies", "dev"))
TRAIN_009 = Job("train", "configs/exp/009-baseline.yaml", ())
LOG = logging.getLogger("test_run_queue")


class FakeJobs:
    def __init__(self, exits: dict[Job, int | BaseException | type[BaseException]] | None = None):
        self.exits = exits or {}
        self.launched: list[Job] = []

    def __call__(self, job: Job) -> int:
        self.launched.append(job)
        outcome = self.exits.get(job, 0)
        if isinstance(outcome, BaseException | type):
            raise outcome
        return outcome


def write_queue(repo: Path, text: str, configs: tuple[str, ...] = ()) -> Path:
    for config in configs:
        (repo / config).parent.mkdir(parents=True, exist_ok=True)
        (repo / config).write_text("{}\n", encoding="utf8")
    path = repo / "configs" / "queue" / "test.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    return path


def test_a_queue_file_lists_its_jobs_in_order(tmp_path):
    path = write_queue(
        tmp_path,
        "jobs:\n"
        "  - train: configs/exp/005-smoke.yaml\n"
        "    args: [--limit, 8, --epochs, 1]\n"
        "  - label: configs/labels/derived-v0.yaml\n"
        "    args: [--studies, dev]\n"
        "  - train: configs/exp/009-baseline.yaml\n",
        configs=(TRAIN.config, LABEL.config, TRAIN_009.config),
    )

    assert load_queue(path, tmp_path) == [TRAIN, LABEL, TRAIN_009]


def test_an_empty_queue_file_has_no_jobs(tmp_path):
    assert load_queue(write_queue(tmp_path, "jobs: []\n"), tmp_path) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("jobs:\n  - evaluate: configs/exp/005-smoke.yaml\n", "train or label"),
        (
            "jobs:\n  - train: configs/exp/005-smoke.yaml\n    label: configs/labels/derived-v0.yaml\n",
            "train or label",
        ),
        ("jobs:\n  - train: configs/exp/404-missing.yaml\n", "404-missing.yaml"),
        ("jobs:\n  - train: configs/exp/005-smoke.yaml\n    args: [--gpus, '0,1,2']\n", "--gpus"),
        ("jobs:\n  - train: configs/exp/005-smoke.yaml\n  - train: configs/exp/005-smoke.yaml\n", "twice"),
        ("jobs:\n  - train: configs/exp/005-smoke.yaml\n    gpus: 2\n", "gpus"),
    ],
    ids=["unknown kind", "two kinds", "missing config", "gpus in args", "duplicate", "unknown key"],
)
def test_a_malformed_queue_file_is_refused(tmp_path, text, message):
    path = write_queue(tmp_path, text, configs=(TRAIN.config, LABEL.config))

    with pytest.raises(ValueError, match=message):
        load_queue(path, tmp_path)


def test_a_training_job_refills_the_ram_cache_then_trains_on_gpus_1_to_3():
    assert job_command(TRAIN) == [
        "docker", "compose", "-f", "env/docker/compose.yaml", "run", "--rm", "-T", "--name", "rsna-queue-job",
        "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "-e", "PYTHONUNBUFFERED=1", "train", "bash", "-c",
        (
            "trap 'exit 3' INT TERM; python scripts/copy_cache_to_ram.py & wait $! || exit $?; "
            "exec python scripts/train.py --config configs/exp/005-smoke.yaml --gpus 1,2,3 "
            "--limit 8 --epochs 1"
        ),
    ]  # fmt: skip


def test_a_labelling_job_runs_in_the_label_service():
    assert job_command(LABEL) == [
        "docker", "compose", "-f", "env/docker/compose.yaml", "run", "--rm", "-T", "--name", "rsna-queue-job",
        "-e", "PYTHONUNBUFFERED=1", "label",
        "python", "scripts/derive_labels.py", "--config", "configs/labels/derived-v0.yaml",
        "--studies", "dev",
    ]  # fmt: skip


def test_jobs_run_in_queue_order(tmp_path):
    jobs = FakeJobs()

    result = run_queue([TRAIN, LABEL, TRAIN_009], state_file=tmp_path / "state.json", launch=jobs, log=LOG)

    assert result.status == "finished"
    assert jobs.launched == [TRAIN, LABEL, TRAIN_009]


def test_finished_jobs_are_skipped_on_the_next_run(tmp_path):
    state = tmp_path / "state.json"
    run_queue([TRAIN, LABEL], state_file=state, launch=FakeJobs(), log=LOG)
    jobs = FakeJobs()

    run_queue([TRAIN, LABEL, TRAIN_009], state_file=state, launch=jobs, log=LOG)

    assert jobs.launched == [TRAIN_009]


def test_a_job_with_changed_arguments_is_not_finished(tmp_path):
    state = tmp_path / "state.json"
    run_queue([TRAIN], state_file=state, launch=FakeJobs(), log=LOG)
    full = Job("train", TRAIN.config, ())
    jobs = FakeJobs()

    run_queue([full], state_file=state, launch=jobs, log=LOG)

    assert jobs.launched == [full]


def test_a_stopped_job_stops_the_queue(tmp_path):
    jobs = FakeJobs({LABEL: EXIT_STOPPED})

    result = run_queue([TRAIN, LABEL, TRAIN_009], state_file=tmp_path / "state.json", launch=jobs, log=LOG)

    assert result.status == "stopped"
    assert jobs.launched == [TRAIN, LABEL]


def test_the_stopped_job_is_resumed_first_by_the_next_run(tmp_path):
    state = tmp_path / "state.json"
    run_queue([TRAIN, LABEL, TRAIN_009], state_file=state, launch=FakeJobs({LABEL: EXIT_STOPPED}), log=LOG)
    jobs = FakeJobs()

    result = run_queue([TRAIN, LABEL, TRAIN_009], state_file=state, launch=jobs, log=LOG)

    assert result.status == "finished"
    assert jobs.launched == [LABEL, TRAIN_009]


def test_ctrl_c_during_a_job_stops_the_queue(tmp_path):
    jobs = FakeJobs({TRAIN: KeyboardInterrupt})

    result = run_queue([TRAIN, LABEL], state_file=tmp_path / "state.json", launch=jobs, log=LOG)

    assert result.status == "stopped"
    assert jobs.launched == [TRAIN]


def test_a_job_interrupted_by_ctrl_c_is_not_finished(tmp_path):
    state = tmp_path / "state.json"
    run_queue([TRAIN], state_file=state, launch=FakeJobs({TRAIN: KeyboardInterrupt}), log=LOG)
    jobs = FakeJobs()

    run_queue([TRAIN], state_file=state, launch=jobs, log=LOG)

    assert jobs.launched == [TRAIN]


def test_a_failing_job_stops_the_queue_with_its_exit_code_and_log(tmp_path):
    jobs = FakeJobs({LABEL: 137})

    result = run_queue([TRAIN, LABEL, TRAIN_009], state_file=tmp_path / "state.json", launch=jobs, log=LOG)

    assert result.status == "failed"
    assert jobs.launched == [TRAIN, LABEL]
    assert "job 2 of 3" in result.message
    assert "exit code 137" in result.message
    assert "logs/derive-labels-derived-v0.log" in result.message


def test_a_failed_training_job_points_at_its_experiment_log(tmp_path):
    result = run_queue([TRAIN], state_file=tmp_path / "state.json", launch=FakeJobs({TRAIN: 1}), log=LOG)

    assert "logs/005-smoke.log" in result.message


def test_progress_and_failures_go_to_the_log(tmp_path, caplog):
    state = tmp_path / "state.json"
    run_queue([TRAIN], state_file=state, launch=FakeJobs(), log=LOG)

    with caplog.at_level(logging.INFO, logger=LOG.name):
        run_queue([TRAIN, LABEL], state_file=state, launch=FakeJobs({LABEL: 1}), log=LOG)

    text = caplog.text
    assert "job 1 of 2 already finished" in text
    assert "job 2 of 2 start: label configs/labels/derived-v0.yaml --studies dev" in text
    assert "exit code 1" in text


def run_script(queue: Path, paths_yaml: Path) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--queue",
        str(queue),
        "--profile",
        "synthetic",
        "--paths",
        str(paths_yaml),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_the_script_refuses_a_malformed_queue_file(tmp_path, synthetic_paths_yaml):
    path = write_queue(tmp_path, "jobs:\n  - evaluate: configs/exp/005-smoke.yaml\n")

    result = run_script(path, synthetic_paths_yaml)

    assert result.returncode == 2
    assert "train or label" in result.stderr


def test_the_script_finishes_an_empty_queue_and_logs_it(tmp_path, synthetic_paths_yaml):
    path = write_queue(tmp_path, "jobs: []\n")

    result = run_script(path, synthetic_paths_yaml)

    assert result.returncode == 0, result.stderr
    assert "finished" in (tmp_path / "logs" / "queue-test.log").read_text(encoding="utf8")


QUEUE_FILES = sorted((REPO / "configs" / "queue").glob("*.yaml"))


@pytest.mark.parametrize("path", QUEUE_FILES, ids=lambda path: path.stem)
def test_every_committed_queue_file_loads(path):
    load_queue(path, REPO)


def test_an_entry_that_is_not_a_mapping_is_refused(tmp_path):
    path = write_queue(tmp_path, "jobs:\n  - configs/exp/005-smoke.yaml\n", configs=(TRAIN.config,))

    with pytest.raises(TypeError, match="mapping"):
        load_queue(path, tmp_path)


def test_a_job_that_finished_as_ctrl_c_arrived_is_recorded_and_the_queue_stops(tmp_path):
    state = tmp_path / "state.json"
    result = run_queue([TRAIN, LABEL], state_file=state, launch=FakeJobs({TRAIN: JobInterrupted(0)}), log=LOG)
    jobs = FakeJobs()

    run_queue([TRAIN, LABEL], state_file=state, launch=jobs, log=LOG)

    assert result.status == "stopped"
    assert jobs.launched == [LABEL]


def test_a_job_docker_refused_to_start_points_at_a_leftover_container(tmp_path):
    result = run_queue([TRAIN], state_file=tmp_path / "state.json", launch=FakeJobs({TRAIN: 125}), log=LOG)

    assert "docker ps" in result.message


def test_sigterm_acts_as_ctrl_c_inside_the_block():
    with pytest.raises(KeyboardInterrupt), sigterm_as_ctrl_c():
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)


def test_sigterm_handling_is_restored_after_the_block():
    before = signal.getsignal(signal.SIGTERM)
    with sigterm_as_ctrl_c():
        pass

    assert signal.getsignal(signal.SIGTERM) is before


def training_job_in(tmp_path: Path, copy_body: str) -> subprocess.Popen:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "copy_cache_to_ram.py").write_text(copy_body, encoding="utf8")
    (scripts / "train.py").write_text(
        "import pathlib, sys; pathlib.Path('trained').write_text(' '.join(sys.argv[1:]))\n", encoding="utf8"
    )
    script = job_command(TRAIN)[-1]
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.Popen(["bash", "-c", script], cwd=tmp_path, env=env)


def test_a_training_job_trains_after_the_refill(tmp_path):
    job = training_job_in(tmp_path, "pass\n")

    assert job.wait(timeout=60) == 0
    assert (tmp_path / "trained").read_text(encoding="utf8").startswith("--config configs/exp/005-smoke.yaml")


def test_a_failed_refill_fails_the_training_job_without_training(tmp_path):
    job = training_job_in(tmp_path, "raise SystemExit(2)\n")

    assert job.wait(timeout=60) == 2
    assert not (tmp_path / "trained").exists()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_during_the_refill_stops_the_training_job_without_training(tmp_path, signum):
    job = training_job_in(tmp_path, "import pathlib, time\npathlib.Path('copying').touch()\ntime.sleep(30)\n")
    deadline = time.monotonic() + 30
    while not (tmp_path / "copying").exists() and time.monotonic() < deadline:
        time.sleep(0.05)

    job.send_signal(signum)

    assert job.wait(timeout=30) == EXIT_STOPPED
    assert not (tmp_path / "trained").exists()
