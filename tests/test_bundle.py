import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from rsna.config import load_paths
from rsna.data.tables import load_submission_header, load_test_study_table
from rsna.infer.bundle import (
    CHECKPOINTS_DATASET,
    CHECKPOINTS_MARKER,
    CODE_DATASET,
    CODE_MARKER,
    WHEELS_DATASET,
    WHEELS_MARKER,
    build_bundle,
    build_checkpoints_bundle,
    check_proxies_reported,
    find_dataset,
    install_wheels,
)
from rsna.infer.submission import validate_submission

ROOT = Path(__file__).resolve().parents[1]
VERSION = "s256-mmpad-p005-995"  # the default Cache version of the run fixture
SMOKE_RUN = "006-smoke-3gpu"
REQUIREMENTS = """\
# a comment
numpy==2.0.2
pylibjpeg==2.1.0
pylibjpeg-libjpeg==2.4.0
pylibjpeg-openjpeg==2.6.0  # trailing comment
jupyterlab
"""
WHEELS = {
    "pylibjpeg==2.1.0": "pylibjpeg-2.1.0-py3-none-any.whl",
    "pylibjpeg-libjpeg==2.4.0": "pylibjpeg_libjpeg-2.4.0-cp312-cp312-"
    "manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
    "pylibjpeg-openjpeg==2.6.0": "pylibjpeg_openjpeg-2.6.0-cp312-cp312-"
    "manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
}


def fake_repo(root):
    for rel in ("src/rsna/__init__.py", "src/rsna/config.py", "src/rsna/infer/predict.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# code\n", encoding="utf8")
    (root / "src/rsna/__pycache__").mkdir()
    (root / "src/rsna/__pycache__/config.cpython-312.pyc").write_bytes(b"\0")
    (root / "configs").mkdir()
    (root / "configs/paths.yaml").write_text("kaggle: {}\n", encoding="utf8")
    (root / "env/docker").mkdir(parents=True)
    (root / "env/docker/requirements.txt").write_text(REQUIREMENTS, encoding="utf8")
    (root / "tests").mkdir()
    (root / "tests/test_x.py").write_text("# test\n", encoding="utf8")
    return root


def fake_download(files):
    requested = []

    def download(requirements, dest):
        requested.extend(requirements)
        for requirement in requirements:
            (dest / files[requirement]).write_bytes(b"wheel")

    download.requested = requested
    return download


def build(tmp_path, make_cache_version, files=WHEELS):
    repo = fake_repo(tmp_path / "repo")
    version = make_cache_version(tmp_path / "cache")
    download = fake_download(files)
    out = tmp_path / "bundle"
    build_bundle(repo, version, out, git_commit="abc123", download=download)
    return out, download


def listed(directory):
    return sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())


def test_code_folder_holds_the_package_configs_and_cache_params(tmp_path, make_cache_version):
    out, _ = build(tmp_path, make_cache_version)

    assert listed(out / CODE_DATASET) == [
        "cache/s256-mmpad-p005-995/params.json",
        "configs/paths.yaml",
        CODE_MARKER,
        "src/rsna/__init__.py",
        "src/rsna/config.py",
        "src/rsna/infer/predict.py",
    ]


def test_code_marker_records_commit_cache_version_and_wheels(tmp_path, make_cache_version):
    out, _ = build(tmp_path, make_cache_version)

    marker = json.loads((out / CODE_DATASET / CODE_MARKER).read_text(encoding="utf8"))

    assert marker["git_commit"] == "abc123"
    assert marker["cache_version"] == "s256-mmpad-p005-995"
    assert marker["wheels"] == {
        "pylibjpeg": "2.1.0",
        "pylibjpeg-libjpeg": "2.4.0",
        "pylibjpeg-openjpeg": "2.6.0",
    }


def test_wheels_folder_holds_one_wheel_per_decoder_at_the_pinned_version(tmp_path, make_cache_version):
    out, download = build(tmp_path, make_cache_version)

    assert download.requested == ["pylibjpeg==2.1.0", "pylibjpeg-libjpeg==2.4.0", "pylibjpeg-openjpeg==2.6.0"]
    assert listed(out / WHEELS_DATASET) == sorted([*WHEELS.values(), WHEELS_MARKER])
    marker = json.loads((out / WHEELS_DATASET / WHEELS_MARKER).read_text(encoding="utf8"))
    assert marker == {"pylibjpeg": "2.1.0", "pylibjpeg-libjpeg": "2.4.0", "pylibjpeg-openjpeg": "2.6.0"}


@pytest.mark.parametrize("dataset", [CODE_DATASET, WHEELS_DATASET])
def test_each_folder_is_zipped_for_upload_with_its_layout(tmp_path, make_cache_version, dataset):
    out, _ = build(tmp_path, make_cache_version)

    with zipfile.ZipFile(out / f"{dataset}.zip") as archive:
        assert sorted(archive.namelist()) == listed(out / dataset)


def test_a_wheel_at_another_version_is_refused(tmp_path, make_cache_version):
    files = {**WHEELS, "pylibjpeg==2.1.0": "pylibjpeg-2.0.0-py3-none-any.whl"}

    with pytest.raises(ValueError, match=r"pylibjpeg.*2\.0\.0"):
        build(tmp_path, make_cache_version, files)


def test_a_wheel_for_another_python_is_refused(tmp_path, make_cache_version):
    files = {
        **WHEELS,
        "pylibjpeg-libjpeg==2.4.0": "pylibjpeg_libjpeg-2.4.0-cp311-cp311-manylinux_2_17_x86_64.whl",
    }

    with pytest.raises(ValueError, match="cp311"):
        build(tmp_path, make_cache_version, files)


def test_a_wheel_needing_a_newer_glibc_is_refused(tmp_path, make_cache_version):
    files = {
        **WHEELS,
        "pylibjpeg-openjpeg==2.6.0": "pylibjpeg_openjpeg-2.6.0-cp312-cp312-manylinux_2_39_x86_64.whl",
    }

    with pytest.raises(ValueError, match="manylinux_2_39"):
        build(tmp_path, make_cache_version, files)


def test_a_rebuild_leaves_no_stale_files(tmp_path, make_cache_version):
    out, _ = build(tmp_path, make_cache_version)
    (out / CODE_DATASET / "src/rsna/removed.py").write_text("# gone\n", encoding="utf8")
    (out / WHEELS_DATASET / "old-1.0-py3-none-any.whl").write_bytes(b"wheel")

    build_bundle(tmp_path / "repo", tmp_path / "cache/s256-mmpad-p005-995", out, git_commit="def456",
                 download=fake_download(WHEELS))  # fmt: skip

    assert "src/rsna/removed.py" not in listed(out / CODE_DATASET)
    assert "old-1.0-py3-none-any.whl" not in listed(out / WHEELS_DATASET)


def test_a_cache_version_without_params_is_refused(tmp_path):
    repo = fake_repo(tmp_path / "repo")
    (tmp_path / "cache/v").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="params.json"):
        build_bundle(repo, tmp_path / "cache/v", tmp_path / "bundle", git_commit=None,
                     download=fake_download(WHEELS))  # fmt: skip


@pytest.mark.parametrize("where", ["rsna-knee-code", "datasets/someone/rsna-knee-code"])
def test_a_dataset_is_found_by_its_marker_under_the_input_root(tmp_path, where):
    (tmp_path / where).mkdir(parents=True)
    (tmp_path / where / CODE_MARKER).write_text("{}", encoding="utf8")
    (tmp_path / "competition/test_series/1/1.1").mkdir(parents=True)

    assert find_dataset(tmp_path, CODE_MARKER) == tmp_path / where


def test_a_missing_dataset_is_a_loud_failure(tmp_path):
    with pytest.raises(FileNotFoundError, match=WHEELS_MARKER):
        find_dataset(tmp_path, WHEELS_MARKER)


def test_two_copies_of_a_dataset_are_refused(tmp_path):
    for where in ("a", "b"):
        (tmp_path / where).mkdir()
        (tmp_path / where / CODE_MARKER).write_text("{}", encoding="utf8")

    with pytest.raises(RuntimeError, match="2 datasets"):
        find_dataset(tmp_path, CODE_MARKER)


def test_importing_the_bundle_module_leaves_pydicom_unimported():
    code = "import sys, rsna.infer.bundle; print(any(m.startswith('pydicom') for m in sys.modules))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"


def test_wheels_at_versions_other_than_the_installed_ones_fail_loudly(tmp_path):
    (tmp_path / WHEELS_MARKER).write_text(json.dumps({"pylibjpeg": "0.0.1"}), encoding="utf8")

    with pytest.raises(RuntimeError, match="pylibjpeg"):
        install_wheels(tmp_path)


@pytest.mark.slow
def test_the_notebook_writes_a_valid_submission_from_the_bundle_on_the_raw_data_sample(tmp_path):
    # Downloads the wheels (internet), bundles the smoke run's checkpoints, then runs the notebook
    # as the Kaggle Runtime would, the fold ensemble on the GPUs.
    paths = load_paths("raw-sample")
    if not paths.raw.is_dir() or not (paths.checkpoints / SMOKE_RUN).is_dir():
        pytest.skip(f"needs the Raw Data sample at {paths.raw} and the {SMOKE_RUN} checkpoints")
    out = tmp_path / "bundle"
    script = [sys.executable, str(ROOT / "scripts/build_bundle.py"), "--profile", "container"]
    script += ["--experiment", SMOKE_RUN]
    built = subprocess.run([*script, "--out", str(out)], capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stderr
    written = paths.submissions / "submission.csv"
    written.unlink(missing_ok=True)

    notebook = ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir", str(tmp_path)]
    notebook.append(str(ROOT / "notebooks/submission.ipynb"))
    env = {**os.environ, "RSNA_ENV": "raw-sample", "RSNA_KAGGLE_INPUT": str(out)}
    ran = subprocess.run(notebook, capture_output=True, text=True, env=env, check=False)

    assert ran.returncode == 0, ran.stderr
    studies = load_test_study_table(paths.tables)
    validate_submission(pd.read_csv(written, dtype={"StudyInstanceUID": str}), studies,
                        load_submission_header(paths.tables))  # fmt: skip
    assert len(studies) == 3
    timing = pd.read_csv(paths.submissions / "prediction-studies.csv", keep_default_na=False)
    assert (timing["fallback_reason"] == "").all()
    assert (timing["model_s"] > 0).all()


def test_wheels_already_installed_at_their_versions_are_not_reinstalled(tmp_path):
    (tmp_path / WHEELS_MARKER).write_text(json.dumps({"pylibjpeg": "2.1.0"}), encoding="utf8")

    assert install_wheels(tmp_path) == {"pylibjpeg": "2.1.0"}


def test_checkpoints_folder_holds_the_best_model_of_every_unit_and_no_optimizer_state(tmp_path, make_run):
    make_run(tmp_path / "006-smoke", folds=[0, 1])

    marker = build_checkpoints_bundle([tmp_path / "006-smoke"], tmp_path / "bundle", cache_version=VERSION)

    folder = tmp_path / "bundle" / CHECKPOINTS_DATASET
    assert listed(folder) == ["006-smoke-fold0-seed0.pt", "006-smoke-fold1-seed0.pt", CHECKPOINTS_MARKER]
    assert json.loads((folder / CHECKPOINTS_MARKER).read_text(encoding="utf8")) == marker
    assert marker["cache_version"] == "s256-mmpad-p005-995"
    assert [(u["experiment"], u["fold"], u["seed"], u["epoch"]) for u in marker["units"]] == [
        ("006-smoke", 0, 0, 1),
        ("006-smoke", 1, 0, 1),
    ]
    assert [u["cv_auc"] for u in marker["units"]] == pytest.approx([0.5, 0.6])
    checkpoint = torch.load(folder / "006-smoke-fold1-seed0.pt", weights_only=False)
    assert set(checkpoint) == {"model_state_dict", "cfg", "experiment", "fold", "seed", "epoch", "cv_auc"}
    assert (tmp_path / "bundle" / f"{CHECKPOINTS_DATASET}.zip").is_file()


def test_a_unit_without_a_best_checkpoint_is_refused(tmp_path, make_run):
    make_run(tmp_path / "006-smoke", folds=[0, 1], missing_best=(1,))

    with pytest.raises(FileNotFoundError, match="fold1-seed0"):
        build_checkpoints_bundle([tmp_path / "006-smoke"], tmp_path / "bundle", cache_version=VERSION)
    assert not (tmp_path / "bundle" / CHECKPOINTS_DATASET).exists()


def test_runs_trained_on_different_inputs_are_not_bundled_together(tmp_path, make_run):
    make_run(tmp_path / "005-a", folds=[0])
    make_run(tmp_path / "006-b", folds=[0], slices=6)

    with pytest.raises(ValueError, match="slices_per_series"):
        build_checkpoints_bundle(
            [tmp_path / "005-a", tmp_path / "006-b"], tmp_path / "bundle", cache_version=VERSION
        )


def test_checkpoints_on_another_cache_version_than_the_code_are_refused_before_writing(tmp_path, make_run):
    make_run(tmp_path / "006-smoke", folds=[0])

    with pytest.raises(ValueError, match="s384-mmpad-p005-995"):
        build_checkpoints_bundle(
            [tmp_path / "006-smoke"], tmp_path / "bundle", cache_version="s384-mmpad-p005-995"
        )
    assert not (tmp_path / "bundle").exists()


def test_the_checkpoints_marker_records_the_runs_finding_proxies(tmp_path, make_run):
    make_run(tmp_path / "009-baseline", folds=[0], proxies={"Synovitis": "Effusion"})

    marker = build_checkpoints_bundle([tmp_path / "009-baseline"], tmp_path / "bundle", cache_version=VERSION)

    assert marker["proxies"] == {"Synovitis": "Effusion"}


def test_a_run_directory_from_before_proxies_bundles_with_none(tmp_path, make_run):
    make_run(tmp_path / "009-baseline", folds=[0])
    stored = tmp_path / "009-baseline" / "config.yaml"
    cfg = yaml.safe_load(stored.read_text(encoding="utf8"))
    del cfg["predict"]
    stored.write_text(yaml.safe_dump(cfg), encoding="utf8")

    marker = build_checkpoints_bundle([tmp_path / "009-baseline"], tmp_path / "bundle", cache_version=VERSION)

    assert marker["proxies"] == {}


def test_a_run_reported_with_its_experiment_configs_proxies_passes(tmp_path, make_run):
    make_run(tmp_path / "009-baseline", folds=[0], proxies={"Synovitis": "Effusion"})
    experiment = tmp_path / "009-baseline.yaml"
    experiment.write_text(
        "data:\n  targets: tiny\npredict:\n  proxies: {Synovitis: Effusion}\n", encoding="utf8"
    )

    check_proxies_reported(tmp_path / "009-baseline", experiment)


def test_a_run_not_reported_again_after_its_proxies_changed_is_refused(tmp_path, make_run):
    make_run(tmp_path / "009-baseline", folds=[0])
    experiment = tmp_path / "009-baseline.yaml"
    experiment.write_text(
        "data:\n  targets: tiny\npredict:\n  proxies: {Synovitis: Effusion}\n", encoding="utf8"
    )

    with pytest.raises(ValueError, match="rerun scripts/train.py"):
        check_proxies_reported(tmp_path / "009-baseline", experiment)


def test_runs_with_different_finding_proxies_are_not_bundled_together(tmp_path, make_run):
    make_run(tmp_path / "005-a", folds=[0], proxies={"Synovitis": "Effusion"})
    make_run(tmp_path / "006-b", folds=[0])

    with pytest.raises(ValueError, match="proxies"):
        build_checkpoints_bundle(
            [tmp_path / "005-a", tmp_path / "006-b"], tmp_path / "bundle", cache_version=VERSION
        )
