import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from rsna.submit import (
    COMPETITION,
    NOTEBOOK_SLUG,
    DatasetVersion,
    SubmissionRefusedError,
    plan_submission,
    submit_candidate,
    submit_version,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "submit.py"
LOG = logging.getLogger("test_submit")
NOTEBOOK = json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def write_bundle(root: Path, *, commit: str = "075ff01", weights: bytes = b"weights") -> Path:
    files = {
        "rsna-knee-code": {
            "rsna-code-bundle.json": json.dumps({"git_commit": commit, "cache_version": "s256"}),
            "src/rsna/__init__.py": "",
        },
        "rsna-knee-wheels": {"rsna-wheels-bundle.json": "{}", "pylibjpeg-2.1.0-py3-none-any.whl": "wheel"},
        "rsna-knee-checkpoints": {
            "rsna-checkpoints-bundle.json": json.dumps(
                {
                    "proxies": {"Synovitis": "Effusion"},
                    "units": [
                        {"file": "009-baseline-fold0-seed0.pt", "experiment": "009-baseline"},
                        {"file": "009-baseline-fold1-seed0.pt", "experiment": "009-baseline"},
                    ],
                }
            ),
            "009-baseline-fold0-seed0.pt": weights,
            "009-baseline-fold1-seed0.pt": weights,
        },
    }
    for dataset, contents in files.items():
        for name, content in contents.items():
            path = root / dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf8")
        (root / f"{dataset}.zip").write_bytes(b"zip of " + dataset.encode())
    return root


class FakeKaggle:
    def __init__(self, *, existing=("rsna-knee-code", "rsna-knee-wheels", "rsna-knee-checkpoints")):
        self.versions = {name: 3 for name in existing}
        self.uploads: list[tuple[str, bool, list[str]]] = []
        self.pushed: dict | None = None
        self.pushed_notebook: str | None = None
        self.submitted: list[tuple[str, int, str]] = []
        self.processing = "ready"
        self.uploaded: set[str] = set()
        # The first reads still show the previous version's run (existence check, stale end).
        self.run_status = ["complete", "complete", "running", "complete"]
        self.notebook_exists = True
        self.refuse_submit = False

    def dataset_version(self, ref: str) -> DatasetVersion | None:
        name = ref.split("/")[1]
        if name not in self.versions:
            return None
        status = self.processing if name in self.uploaded else "ready"
        return DatasetVersion(status, self.versions[name])

    def upload_dataset(self, folder: Path, *, new: bool, notes: str) -> None:
        meta = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf8"))
        name = meta["id"].split("/")[1]
        files = sorted(p.name for p in folder.iterdir() if p.name != "dataset-metadata.json")
        self.uploads.append((meta["id"], new, files))
        self.uploaded.add(name)
        self.versions[name] = self.versions.get(name, 0) + 1

    def push_notebook(self, folder: Path) -> int:
        self.pushed = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf8"))
        self.pushed_notebook = (folder / self.pushed["code_file"]).read_text(encoding="utf8")
        return 7

    def notebook_status(self, ref: str) -> tuple[str, str] | None:
        if not self.notebook_exists:
            return None
        status = self.run_status.pop(0) if len(self.run_status) > 1 else self.run_status[0]
        return status, "cell 3 raised" if status == "error" else ""

    def submit(self, kernel: str, version: int, message: str) -> str:
        if self.refuse_submit:
            raise SubmissionRefusedError("403 Forbidden")
        self.submitted.append((kernel, version, message))
        return "Successfully submitted"


def run(plan, kaggle, tmp_path, **kwargs):
    return submit_candidate(
        plan,
        kaggle,
        stage=tmp_path / "stage",
        notebook=NOTEBOOK,
        state_file=tmp_path / "submit.state.json",
        log=LOG,
        sleep=lambda s: None,
        **kwargs,
    )


def test_a_bundle_never_uploaded_uploads_all_three_datasets(tmp_path):
    bundle = write_bundle(tmp_path / "bundle")

    plan = plan_submission(bundle, tmp_path / "submit.state.json", owner="vv")

    assert [(u.ref, u.changed) for u in plan.uploads] == [
        ("vv/rsna-knee-code", True),
        ("vv/rsna-knee-wheels", True),
        ("vv/rsna-knee-checkpoints", True),
    ]


def test_the_submission_message_names_the_experiments_commit_and_proxies(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")

    assert plan.message == "009-baseline @075ff01, proxies Synovitis<-Effusion"


def test_a_dirty_bundle_is_refused(tmp_path):
    bundle = write_bundle(tmp_path / "bundle", commit="075ff01-dirty")

    with pytest.raises(ValueError, match="dirty"):
        plan_submission(bundle, tmp_path / "submit.state.json", owner="vv")


def test_a_bundle_without_checkpoints_is_refused(tmp_path):
    bundle = write_bundle(tmp_path / "bundle")
    (bundle / "rsna-knee-checkpoints" / "rsna-checkpoints-bundle.json").unlink()

    with pytest.raises(FileNotFoundError, match="rsna-knee-checkpoints"):
        plan_submission(bundle, tmp_path / "submit.state.json", owner="vv")


def test_submitting_uploads_the_zips_pushes_the_notebook_and_submits_its_version(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()

    result = run(plan, kaggle, tmp_path)

    assert result.status == "submitted"
    assert kaggle.uploads == [
        ("vv/rsna-knee-code", False, ["rsna-knee-code.zip"]),
        ("vv/rsna-knee-wheels", False, ["rsna-knee-wheels.zip"]),
        ("vv/rsna-knee-checkpoints", False, ["rsna-knee-checkpoints.zip"]),
    ]
    assert kaggle.submitted == [
        (f"vv/{NOTEBOOK_SLUG}", 7, "009-baseline @075ff01, proxies Synovitis<-Effusion")
    ]


def test_the_notebook_runs_offline_on_t4s_pinned_to_its_original_runtime(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()

    run(plan, kaggle, tmp_path)

    meta = kaggle.pushed
    assert meta["id"] == f"vv/{NOTEBOOK_SLUG}"
    assert meta["enable_internet"] is False
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["docker_image_pinning_type"] == "original"
    assert meta["competition_sources"] == [COMPETITION]
    assert meta["dataset_sources"] == ["vv/rsna-knee-code", "vv/rsna-knee-wheels", "vv/rsna-knee-checkpoints"]
    assert kaggle.pushed_notebook == NOTEBOOK


def test_an_unchanged_dataset_is_not_uploaded_again(tmp_path):
    state = tmp_path / "submit.state.json"
    run(plan_submission(write_bundle(tmp_path / "bundle"), state, owner="vv"), FakeKaggle(), tmp_path)
    rebuilt = write_bundle(tmp_path / "rebuilt", weights=b"retrained")
    kaggle = FakeKaggle()

    plan = plan_submission(rebuilt, state, owner="vv")
    run(plan, kaggle, tmp_path)

    assert [u.changed for u in plan.uploads] == [False, False, True]
    assert [ref for ref, _, _ in kaggle.uploads] == ["vv/rsna-knee-checkpoints"]


def test_a_dataset_missing_on_kaggle_is_created_private(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle(existing=("rsna-knee-code", "rsna-knee-wheels"))

    run(plan, kaggle, tmp_path)

    assert ("vv/rsna-knee-checkpoints", True, ["rsna-knee-checkpoints.zip"]) in kaggle.uploads


def test_a_refused_submission_leaves_the_steps_to_click(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.refuse_submit = True

    result = run(plan, kaggle, tmp_path)

    assert result.status == "manual"
    assert result.version == 7
    assert "403 Forbidden" in result.message
    assert f"https://www.kaggle.com/competitions/{COMPETITION}" in result.message
    assert "Version 7" in result.message


def test_a_failed_notebook_run_is_not_submitted(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.run_status = ["complete", "running", "error"]

    result = run(plan, kaggle, tmp_path)

    assert result.status == "failed"
    assert "cell 3 raised" in result.message
    assert kaggle.submitted == []


def test_a_dataset_whose_processing_fails_stops_before_the_notebook(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.processing = "failed"

    result = run(plan, kaggle, tmp_path)

    assert result.status == "failed"
    assert kaggle.pushed is None


def test_a_dataset_whose_processing_failed_is_uploaded_again_next_time(tmp_path):
    state = tmp_path / "submit.state.json"
    bundle = write_bundle(tmp_path / "bundle")
    kaggle = FakeKaggle()
    kaggle.processing = "failed"
    run(plan_submission(bundle, state, owner="vv"), kaggle, tmp_path)

    plan = plan_submission(bundle, state, owner="vv")

    assert [u.changed for u in plan.uploads] == [True, True, True]


def test_the_previous_versions_finished_run_is_not_taken_for_the_pushed_one(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.run_status = ["complete", "complete", "running", "error"]

    result = run(plan, kaggle, tmp_path)

    assert result.status == "failed"
    assert kaggle.submitted == []


def test_a_missing_notebook_is_not_created_by_the_push(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.notebook_exists = False

    result = run(plan, kaggle, tmp_path)

    assert result.status == "failed"
    assert "rsna-knee-submission" in result.message
    assert kaggle.pushed is None


def test_a_notebook_run_that_does_not_finish_in_time_fails_with_its_page(tmp_path):
    plan = plan_submission(write_bundle(tmp_path / "bundle"), tmp_path / "submit.state.json", owner="vv")
    kaggle = FakeKaggle()
    kaggle.run_status = ["complete", "running"]
    clock = iter(range(0, 10**6, 60))

    result = run(plan, kaggle, tmp_path, run_timeout_s=600, clock=lambda: next(clock))

    assert result.status == "failed"
    assert f"https://www.kaggle.com/code/vv/{NOTEBOOK_SLUG}" in result.message
    assert "--version 7" in result.message
    assert kaggle.submitted == []


def test_an_already_pushed_version_is_submitted_alone(tmp_path):
    kaggle = FakeKaggle()

    result = submit_version(kaggle, owner="vv", version=5, message="009-baseline @075ff01", log=LOG)

    assert result.status == "submitted"
    assert kaggle.submitted == [(f"vv/{NOTEBOOK_SLUG}", 5, "009-baseline @075ff01")]
    assert kaggle.uploads == []


def run_script(*args: str, paths_yaml: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), *args, "--profile", "synthetic", "--paths", str(paths_yaml)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_the_dry_run_lists_the_uploads_the_push_and_the_message(tmp_path, synthetic_paths_yaml):
    write_bundle(tmp_path / "bundle")

    result = run_script("--dry-run", "--owner", "vv", paths_yaml=synthetic_paths_yaml)

    assert result.returncode == 0, result.stderr
    assert "vv/rsna-knee-checkpoints: upload" in result.stdout
    assert f"push vv/{NOTEBOOK_SLUG}" in result.stdout
    assert "009-baseline @075ff01, proxies Synovitis<-Effusion" in result.stdout
    assert not (tmp_path / "logs" / "submit.state.json").exists()


def test_the_dry_run_refuses_a_missing_bundle(tmp_path, synthetic_paths_yaml):
    result = run_script("--dry-run", paths_yaml=synthetic_paths_yaml)

    assert result.returncode == 2
    assert "build_bundle.py" in result.stderr
