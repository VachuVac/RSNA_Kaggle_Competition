import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from rsna.config import load_paths
from rsna.data.cache import write_array, write_index, write_params
from rsna.data.tables import FINDINGS
from rsna.data.targets import labelled_only_targets, write_targets
from rsna.data.transform import TransformParams
from rsna.preprocess.series_headers import HEADER_TABLE_FILE
from rsna.train.config import load_config
from rsna.train.metrics import AucResult
from rsna.train.run import experiment_report, run_experiment

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
VERSION = "s256-mmpad-p005-995"
STUDIES = [f"s{i}" for i in range(10)]
UNWEIGHTED = "s9"  # Report-only, so every weight is 0; its Cache arrays are absent
EXPERIMENT = f"""
paths_profile: synthetic
folds: [0]
seeds: [0]
data:
  cache_version: {VERSION}
  targets: tiny
model:
  encoder: tiny
  pretrained: false
  grad_checkpointing: false
  gru_hidden: 8
  attention_hidden: 4
  compile: false
train:
  epochs: 2
  global_batch: 4
  bf16: false
"""


def write_world(root: Path) -> None:
    """Tables, a Cache version, the header table and Training Target version `tiny` under `root`."""
    tables = root / "cache" / "tables"
    tables.mkdir(parents=True)
    study_table = pd.DataFrame({"StudyInstanceUID": STUDIES, "Report": "r"})
    for j, finding in enumerate(FINDINGS):
        study_table[finding] = [float((i + j) % 2) for i in range(len(STUDIES) - 1)] + [np.nan]
    study_table.to_csv(tables / "train.csv", index=False)
    series, index = [], []
    directory = root / "cache" / VERSION
    write_params(directory, TransformParams(), git_commit="abc")
    rng = np.random.default_rng(0)
    for i, study in enumerate(STUDIES):
        for plane, n in (("Sagittal", 5 + i), ("Coronal", 3)):
            uid = f"{study}.{plane}"
            series.append([study, uid, i % 2, i % 2, plane])
            array = write_array(directory, uid, rng.integers(0, 256, (n, 16, 16), dtype=np.uint8))
            index.append([study, uid, "ok", n, array])
            if study == UNWEIGHTED:
                (directory / array).unlink()
    columns = [
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "Fluid_Sensitive",
        "Fat_Suppression",
        "Anatomical_Plane",
    ]
    pd.DataFrame(series, columns=columns).to_csv(tables / "train_series.csv", index=False)
    pd.DataFrame(columns=columns).to_csv(tables / "test_series.csv", index=False)
    write_index(
        directory,
        pd.DataFrame(index, columns=["StudyInstanceUID", "SeriesInstanceUID", "status", "n_kept", "array"]),
    )
    headers = pd.DataFrame({"StudyInstanceUID": STUDIES, "SeriesInstanceUID": STUDIES, "PatientID": STUDIES})
    headers.to_parquet(root / "cache" / HEADER_TABLE_FILE)
    write_targets(labelled_only_targets(study_table), root / "cache", "tiny", study_table)


def write_experiment(root: Path) -> tuple[Path, Path]:
    """The world, the tiny experiment config and a paths YAML (profile `synthetic`) under `root`."""
    write_world(root)
    config = root / "005-tiny.yaml"
    config.write_text(EXPERIMENT, encoding="utf8")
    paths_yaml = root / "paths.yaml"
    locations = {"repo": "", "cache": "cache", "tables": "cache/tables", "checkpoints": "checkpoints"}
    profile = {key: (root / rel).as_posix() for key, rel in locations.items()}
    profile["submissions"] = (root / "submissions").as_posix()
    paths_yaml.write_text(yaml.safe_dump({"synthetic": profile}), encoding="utf8")
    return config, paths_yaml


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    config, paths_yaml = write_experiment(root)
    paths = load_paths("synthetic", paths_yaml)
    report = run_experiment(load_config(config), root / "run", paths, torch.device("cpu"))
    return root / "run", report


def test_a_unit_writes_a_checkpoint_and_validation_predictions_every_epoch(finished):
    run_dir, _ = finished
    unit = run_dir / "fold0-seed0"

    assert (unit / "last.pt").is_file()
    assert sorted(p.name for p in (unit / "predictions").iterdir()) == [
        "epoch-000.parquet",
        "epoch-001.parquet",
    ]


def test_the_checkpoint_holds_the_rule_keys_of_the_last_epoch(finished):
    run_dir, _ = finished

    checkpoint = torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)

    assert set(checkpoint) == {
        "epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "cfg", "cv_auc",
    }  # fmt: skip
    assert checkpoint["epoch"] == 1
    assert checkpoint["cfg"]["data"]["targets"] == "tiny"


def test_oof_holds_one_row_per_weighted_validation_study_with_probabilities(finished):
    run_dir, _ = finished

    oof = pd.read_parquet(run_dir / "fold0-seed0" / "oof.parquet")

    assert list(oof.columns) == ["StudyInstanceUID", "fold", "seed", *FINDINGS]
    assert len(oof) == 2
    assert set(oof["fold"]) == {0} and set(oof["seed"]) == {0}
    assert oof[list(FINDINGS)].to_numpy().min() >= 0 and oof[list(FINDINGS)].to_numpy().max() <= 1


def test_the_run_directory_holds_the_merged_config_and_the_report(finished):
    run_dir, report = finished

    assert (run_dir / "config.yaml").is_file()
    assert json.loads((run_dir / "report.json").read_text(encoding="utf8")) == report
    assert [(u["fold"], u["seed"]) for u in report["units"]] == [(0, 0)]
    assert "macro AUC" in (run_dir / "report.md").read_text(encoding="utf8")


def test_the_report_holds_the_validation_macro_auc_of_the_last_checkpoint(finished):
    run_dir, report = finished

    checkpoint = torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)

    assert report["units"][0]["macro_auc"] == _json_or_none(checkpoint["cv_auc"])


def _json_or_none(value):
    return None if math.isnan(value) else pytest.approx(value)


def test_a_study_whose_weights_are_all_zero_is_never_sampled(finished):
    # UNWEIGHTED has no Cache arrays: reading it would have failed the run.
    run_dir, _ = finished

    oof = pd.read_parquet(run_dir / "fold0-seed0" / "oof.parquet")

    assert UNWEIGHTED not in set(oof["StudyInstanceUID"])


def test_the_report_averages_the_units_per_fold_and_per_finding():
    nan = math.nan
    first = AucResult(0.6, {"ACL": 0.5, "MCL": 0.7} | dict.fromkeys(FINDINGS[2:], nan), list(FINDINGS[2:]))
    second = AucResult(0.8, {"ACL": 0.9, "MCL": nan} | dict.fromkeys(FINDINGS[2:], nan), list(FINDINGS[1:]))

    report = experiment_report({(0, 0): first, (1, 0): second})

    assert report["macro_auc_mean"] == pytest.approx(0.7)
    assert report["per_finding"]["ACL"] == pytest.approx(0.7)
    assert report["per_finding"]["MCL"] == pytest.approx(0.7)
    assert report["per_finding"]["Fracture"] is None
    assert report["units"][1] == {"fold": 1, "seed": 0, "macro_auc": 0.8, "skipped": list(FINDINGS[1:])}


def test_the_script_trains_one_limited_epoch(tmp_path):
    config, paths_yaml = write_experiment(tmp_path)
    cmd = [
        sys.executable, str(SCRIPT), "--config", str(config), "--paths", str(paths_yaml),
        "--limit", "2", "--epochs", "1", "--device", "cpu", "--workers", "0",
    ]  # fmt: skip

    result = subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")

    assert result.returncode == 0, result.stderr
    unit = tmp_path / "checkpoints" / "005-tiny" / "fold0-seed0"
    assert len(pd.read_parquet(unit / "oof.parquet")) == 2
    assert torch.load(unit / "last.pt", map_location="cpu", weights_only=False)["epoch"] == 0
