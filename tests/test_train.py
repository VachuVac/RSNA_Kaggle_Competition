import json
import logging
import math
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from rsna.config import load_paths
from rsna.data.cache import write_array, write_index, write_params
from rsna.data.tables import FINDINGS
from rsna.data.targets import WEIGHT_COLUMNS, derived_source, labelled_only_targets, write_targets
from rsna.data.transform import TransformParams
from rsna.preprocess.series_headers import HEADER_TABLE_FILE, IOP_COLUMNS
from rsna.run_queue import EXIT_STOPPED
from rsna.train.config import load_config
from rsna.train.metrics import AucResult, macro_auc
from rsna.train.run import (
    BatchPlan,
    CodeState,
    RunRefusedError,
    batch_plan,
    experiment_report,
    external_check,
    run_experiment,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
VERSION = "s256-mmpad-p005-995"
STUDIES = [f"s{i}" for i in range(10)]
ORIENTATION = {"Sagittal": [0, 1, 0, 0, 0, -1], "Coronal": [1, 0, 0, 0, 0, -1]}  # ImageOrientationPatient
STUDY = "StudyInstanceUID"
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
DETERMINISTIC = EXPERIMENT.replace("  bf16: false", "  bf16: false\n  deterministic: true")
HELD_OUT = EXPERIMENT.replace("folds: [0]", "folds: [0, 1]").replace(
    "  targets: tiny", "  targets: derived\n  hold_out_labelled: true"
)
HELD_OUT_LABELLED = STUDIES[:5]  # the rest are Report-only
LONG = EXPERIMENT.replace("  epochs: 2", "  epochs: 100")
CPU = [torch.device("cpu")]


def write_world(root: Path, labelled: int = len(STUDIES) - 1) -> None:
    """Tables, a Cache version, the header table and Training Target versions under `root`.

    The first `labelled` Studies are Labelled, the rest Report-only. Version `tiny` is the
    Labelled-only one; version `derived` also gives every Report-only Study but UNWEIGHTED a
    Derived Label with weight 1.
    """
    tables = root / "cache" / "tables"
    tables.mkdir(parents=True)
    study_table = pd.DataFrame({"StudyInstanceUID": STUDIES, "Report": "r"})
    for j, finding in enumerate(FINDINGS):
        study_table[finding] = [float((i + j) % 2) if i < labelled else np.nan for i in range(len(STUDIES))]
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
    series_uids = [row[1] for row in series]
    pd.DataFrame(columns=columns).to_csv(tables / "test_series.csv", index=False)
    write_index(
        directory,
        pd.DataFrame(index, columns=["StudyInstanceUID", "SeriesInstanceUID", "status", "n_kept", "array"]),
    )
    headers = pd.DataFrame(
        [[uid.split(".")[0], uid, uid.split(".")[0], *ORIENTATION[uid.split(".")[1]]] for uid in series_uids],
        columns=["StudyInstanceUID", "SeriesInstanceUID", "PatientID", *IOP_COLUMNS],
    )
    headers.to_parquet(root / "cache" / HEADER_TABLE_FILE)
    targets = labelled_only_targets(study_table)
    write_targets(targets, root / "cache", "tiny", study_table)
    derived = targets["source"].eq("none") & targets["StudyInstanceUID"].ne(UNWEIGHTED)
    targets.loc[derived, "source"] = derived_source("v0")
    targets.loc[derived, list(WEIGHT_COLUMNS)] = 1.0
    for j, finding in enumerate(FINDINGS):
        targets.loc[derived, finding] = [float((i + j + 1) % 2) for i in range(int(derived.sum()))]
    write_targets(targets, root / "cache", "derived", study_table)


def write_experiment(
    root: Path, experiment: str = EXPERIMENT, labelled: int = len(STUDIES) - 1
) -> tuple[Path, Path]:
    """The world, config text `experiment` and a paths YAML (profile `synthetic`) under `root`."""
    write_world(root, labelled)
    config = root / "005-tiny.yaml"
    config.write_text(experiment, encoding="utf8")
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
    report = run_experiment(load_config(config), root / "run", paths, CPU)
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
        "epoch", "step_in_epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "cfg", "cv_auc", "history",
    }  # fmt: skip
    assert checkpoint["epoch"] == 1
    assert checkpoint["step_in_epoch"] == 2  # 7 train Studies in global batches of 4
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


def test_the_report_gives_the_spread_of_macro_auc_over_seeds_per_fold():
    def result(macro):
        return AucResult(macro, dict.fromkeys(FINDINGS, macro), [])

    report = experiment_report(
        {(0, 0): result(0.6), (0, 1): result(0.7), (0, 2): result(0.8), (1, 0): result(0.5)}
    )

    assert report["seed_spread"] == [
        {
            "fold": 0,
            "seeds": [0, 1, 2],
            "macro_auc_mean": pytest.approx(0.7),
            "macro_auc_std": pytest.approx(0.1),
            "macro_auc_min": pytest.approx(0.6),
            "macro_auc_max": pytest.approx(0.8),
        }
    ]


def test_a_report_of_one_seed_per_fold_has_no_seed_spread():
    report = experiment_report({(0, 0): AucResult(0.6, dict.fromkeys(FINDINGS, 0.6), [])})

    assert report["seed_spread"] == []


@pytest.fixture(scope="module")
def held_out(tmp_path_factory):
    root = tmp_path_factory.mktemp("held-out")
    config, paths_yaml = write_experiment(root, HELD_OUT, labelled=len(HELD_OUT_LABELLED))
    paths = load_paths("synthetic", paths_yaml)
    report = run_experiment(load_config(config), root / "run", paths, CPU)
    return root / "run", report


def test_held_out_labelled_studies_are_neither_trained_nor_validated_on(held_out):
    run_dir, _ = held_out

    oof = pd.concat(pd.read_parquet(run_dir / f"fold{f}-seed0" / "oof.parquet") for f in (0, 1))

    assert len(oof) > 0
    assert not set(oof["StudyInstanceUID"]) & set(HELD_OUT_LABELLED)


def test_a_unit_that_holds_the_labelled_studies_out_finishes(held_out):
    run_dir, _ = held_out

    for fold in (0, 1):
        log = json.loads((run_dir / f"fold{fold}-seed0" / "history.json").read_text(encoding="utf8"))
        assert log[-1]["ended"] == "finished"


def test_each_unit_predicts_the_held_out_labelled_studies_with_its_best_epoch(held_out):
    run_dir, _ = held_out
    unit = run_dir / "fold0-seed0"

    best = torch.load(unit / "best.pt", map_location="cpu", weights_only=False)
    external = pd.read_parquet(unit / "external.parquet")

    assert sorted(external["StudyInstanceUID"]) == HELD_OUT_LABELLED
    expected = pd.read_parquet(unit / "predictions" / f"external-epoch-{best['epoch']:03d}.parquet")
    pd.testing.assert_frame_equal(external, expected)


def test_the_external_check_scores_the_mean_over_units_against_the_annotations():
    annotations = pd.DataFrame(
        {finding: [1.0, 0.0, 1.0, 0.0] for finding in FINDINGS},
        index=pd.Index(list("abcd"), name="StudyInstanceUID"),
    )

    def unit(probs):
        return pd.DataFrame({"StudyInstanceUID": list(probs)} | {f: list(probs.values()) for f in FINDINGS})

    first = unit({"a": 0.9, "b": 0.2, "c": 0.1, "x": 0.5})  # x is not Labelled
    second = unit({"a": 0.7, "b": 0.4, "c": 0.3, "d": 0.1})

    check = external_check([first, second], annotations, held_out=True)

    # means a 0.8, b 0.3, c 0.2, d 0.1; positives a, c: 3 of 4 pairs ranked right
    assert check.result.macro == pytest.approx(0.75)
    assert check.studies == 4 and check.units == 2 and check.held_out


def test_an_external_check_with_no_labelled_study_is_none():
    annotations = pd.DataFrame(
        {finding: [1.0] for finding in FINDINGS}, index=pd.Index(["a"], name="StudyInstanceUID")
    )
    report_only = pd.DataFrame({"StudyInstanceUID": ["x"]} | {finding: [0.5] for finding in FINDINGS})

    assert external_check([report_only], annotations, held_out=True) is None


def test_the_external_check_scores_a_proxied_finding_with_its_proxys_probabilities():
    annotations = pd.DataFrame(
        {finding: [1.0, 0.0, 1.0, 0.0] for finding in FINDINGS},
        index=pd.Index(list("abcd"), name="StudyInstanceUID"),
    )
    probs = {finding: [0.5] * 4 for finding in FINDINGS} | {"Effusion": [0.9, 0.2, 0.1, 0.05]}
    unit = pd.DataFrame({"StudyInstanceUID": list("abcd")} | probs)

    check = external_check([unit], annotations, held_out=True, proxies={"Synovitis": "Effusion"})

    # a 0.9, b 0.2, c 0.1, d 0.05; positives a, c: 3 of 4 pairs ranked right
    assert check.result.per_finding["Synovitis"] == pytest.approx(0.75)
    assert check.proxies == {"Synovitis": "Effusion"}


def test_the_report_of_a_held_out_run_holds_the_external_check_of_its_units(held_out):
    run_dir, report = held_out

    assert report["external"]["held_out"] is True
    assert report["external"]["studies"] == len(HELD_OUT_LABELLED)
    assert report["external"]["units"] == 2
    assert "External check" in (run_dir / "report.md").read_text(encoding="utf8")


def test_without_hold_out_the_external_check_scores_the_labelled_studies_oof(finished):
    run_dir, report = finished

    oof = pd.read_parquet(run_dir / "fold0-seed0" / "oof.parquet")

    assert report["external"]["held_out"] is False
    assert report["external"]["studies"] == len(oof)  # every validation Study of fold 0 is Labelled
    assert not (run_dir / "fold0-seed0" / "external.parquet").exists()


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


def test_best_holds_the_epoch_with_the_highest_validation_macro_auc(finished):
    run_dir, _ = finished
    unit = run_dir / "fold0-seed0"
    targets = pd.read_parquet(run_dir.parent / "cache" / "targets" / "tiny.parquet").set_index(
        "StudyInstanceUID"
    )
    aucs = []
    for epoch in (0, 1):
        predictions = pd.read_parquet(unit / "predictions" / f"epoch-{epoch:03d}.parquet")
        rows = targets.loc[predictions["StudyInstanceUID"]]
        weights = rows[list(WEIGHT_COLUMNS)].to_numpy()
        aucs.append(
            macro_auc(rows[list(FINDINGS)].to_numpy(), weights, predictions[list(FINDINGS)].to_numpy()).macro
        )

    best = torch.load(unit / "best.pt", map_location="cpu", weights_only=False)

    assert best["epoch"] == int(np.nanargmax(aucs))
    assert best["cv_auc"] == pytest.approx(max(aucs))


def test_a_finished_unit_is_skipped(finished):
    run_dir, report = finished
    unit = run_dir / "fold0-seed0"
    written = (unit / "last.pt").stat().st_mtime_ns
    config, paths_yaml = run_dir.parent / "005-tiny.yaml", run_dir.parent / "paths.yaml"

    again = run_experiment(load_config(config), run_dir, load_paths("synthetic", paths_yaml), CPU)

    assert (unit / "last.pt").stat().st_mtime_ns == written
    assert len(json.loads((unit / "history.json").read_text(encoding="utf8"))) == 1
    assert again == report


def test_a_changed_config_is_refused(finished):
    run_dir, _ = finished
    cfg = load_config(run_dir.parent / "005-tiny.yaml")
    cfg["train"]["lr_head"] = 1.0e-3

    with pytest.raises(RunRefusedError, match="train"):
        run_experiment(cfg, run_dir, load_paths("synthetic", run_dir.parent / "paths.yaml"), CPU)


@pytest.fixture(scope="module")
def re_reported(held_out, tmp_path_factory):
    # The held-out run copied, then run again with Synovitis proxied by Effusion.
    run_dir = tmp_path_factory.mktemp("re-reported") / "run"
    shutil.copytree(held_out[0], run_dir)
    root = held_out[0].parent
    cfg = load_config(root / "005-tiny.yaml")
    cfg["predict"]["proxies"] = {"Synovitis": "Effusion"}
    written = (run_dir / "fold0-seed0" / "last.pt").stat().st_mtime_ns
    report = run_experiment(cfg, run_dir, load_paths("synthetic", root / "paths.yaml"), CPU)
    return SimpleNamespace(run_dir=run_dir, report=report, written=written)


def test_a_finished_run_with_changed_proxies_is_not_trained_again(re_reported):
    assert (re_reported.run_dir / "fold0-seed0" / "last.pt").stat().st_mtime_ns == re_reported.written


def test_a_finished_run_with_changed_proxies_is_scored_with_them(re_reported):
    external = re_reported.report["external"]

    assert external["proxies"] == {"Synovitis": "Effusion"}
    # The synthetic annotations of Synovitis are those of Effusion flipped.
    assert external["per_finding"]["Synovitis"] == pytest.approx(1 - external["per_finding"]["Effusion"])


def test_a_report_again_rewrites_the_report_files(re_reported):
    run_dir = re_reported.run_dir

    assert json.loads((run_dir / "report.json").read_text(encoding="utf8")) == re_reported.report
    assert "Synovitis: predicted with Effusion" in (run_dir / "report.md").read_text(encoding="utf8")


def test_a_report_again_stores_the_new_proxies_in_the_run_config(re_reported):
    stored = yaml.safe_load((re_reported.run_dir / "config.yaml").read_text(encoding="utf8"))

    assert stored["predict"]["proxies"] == {"Synovitis": "Effusion"}


def test_a_run_without_proxies_reports_none(held_out):
    assert held_out[1]["external"]["proxies"] == {}


def test_a_smoke_override_on_a_full_unit_is_refused(finished):
    run_dir, _ = finished
    cfg = load_config(run_dir.parent / "005-tiny.yaml")

    with pytest.raises(RunRefusedError, match="limit"):
        run_experiment(cfg, run_dir, load_paths("synthetic", run_dir.parent / "paths.yaml"), CPU, limit=2)


class _StopAt(logging.Handler):
    # Writes the STOP file when the training log reports `progress`, as a developer would.
    def __init__(self, stop_file: Path, progress: str):
        super().__init__(logging.DEBUG)
        self.stop_file, self.progress = stop_file, progress

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith(self.progress):
            self.stop_file.touch()


@contextmanager
def _stop_at(stop_file: Path, progress: str):
    logger = logging.getLogger("rsna.train.run")
    handler, level = _StopAt(stop_file, progress), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.fixture(scope="module")
def resumed(tmp_path_factory):
    # Deterministic: stopped by a STOP file after step 1 of epoch 1 under commit aaa, resumed under
    # a dirty bbb; plus the same config run without interruption.
    root = tmp_path_factory.mktemp("resume")
    config, paths_yaml = write_experiment(root, DETERMINISTIC)
    cfg, paths = load_config(config), load_paths("synthetic", paths_yaml)
    run_dir = root / "run"
    with _stop_at(run_dir / "STOP", "fold 0 seed 0 epoch 1 step 1/"):
        stopped = run_experiment(cfg, run_dir, paths, CPU, code=CodeState("aaa", False))
    at_stop = torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)
    report = run_experiment(cfg, run_dir, paths, CPU, code=CodeState("bbb", True))
    run_experiment(cfg, root / "uninterrupted", paths, CPU, code=CodeState("aaa", False))
    return SimpleNamespace(
        run_dir=run_dir, stopped=stopped, at_stop=at_stop, report=report, uninterrupted=root / "uninterrupted"
    )


def test_a_stop_in_the_last_step_of_a_unit_stops_the_run_before_the_next_unit(tmp_path):
    config, paths_yaml = write_experiment(tmp_path, EXPERIMENT.replace("folds: [0]", "folds: [0, 1]"))
    run_dir = tmp_path / "run"

    with _stop_at(run_dir / "STOP", "fold 0 seed 0 epoch 1 step 2/"):
        stopped = run_experiment(load_config(config), run_dir, load_paths("synthetic", paths_yaml), CPU)

    assert stopped is None
    history = json.loads((run_dir / "fold0-seed0" / "history.json").read_text(encoding="utf8"))
    assert [segment["ended"] for segment in history] == ["finished"]
    assert not (run_dir / "fold1-seed0").exists()


def test_a_stop_file_stops_the_run_after_the_current_step_with_that_step_saved(resumed):
    assert resumed.stopped is None
    assert (resumed.at_stop["epoch"], resumed.at_stop["step_in_epoch"]) == (1, 1)
    assert resumed.at_stop["history"][-1]["ended"] == "stopped"


def test_the_stop_file_is_removed_when_a_run_starts(resumed):
    assert not (resumed.run_dir / "STOP").exists()


def test_a_resumed_unit_equals_an_uninterrupted_one(resumed):
    interrupted, uninterrupted = (
        torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)
        for run_dir in (resumed.run_dir, resumed.uninterrupted)
    )

    assert interrupted["model_state_dict"].keys() == uninterrupted["model_state_dict"].keys()
    for name, tensor in uninterrupted["model_state_dict"].items():
        assert torch.equal(interrupted["model_state_dict"][name], tensor), name
    pd.testing.assert_frame_equal(
        pd.read_parquet(resumed.run_dir / "fold0-seed0" / "oof.parquet"),
        pd.read_parquet(resumed.uninterrupted / "fold0-seed0" / "oof.parquet"),
    )


def test_a_resume_under_another_commit_is_a_new_history_segment(resumed):
    history = json.loads((resumed.run_dir / "fold0-seed0" / "history.json").read_text(encoding="utf8"))

    assert [(s["commit"], s["dirty"], s["start_epoch"], s["start_step"], s["ended"]) for s in history] == [
        ("aaa", False, 0, 0, "stopped"),
        ("bbb", True, 1, 1, "finished"),
    ]


def test_a_history_segment_records_the_runtime_flags_and_overrides(resumed):
    segment = json.loads((resumed.run_dir / "fold0-seed0" / "history.json").read_text(encoding="utf8"))[0]

    keys = ("gpus", "micro_batch", "accumulation", "workers", "limit", "epochs")
    assert {key: segment[key] for key in keys} == {
        "gpus": ["cpu"], "micro_batch": 4, "accumulation": 1, "workers": 0, "limit": None, "epochs": None,
    }  # fmt: skip
    assert segment["start"] <= segment["end"]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_stops_the_script_cleanly_with_a_checkpoint(tmp_path, signum):
    config, paths_yaml = write_experiment(tmp_path, LONG)
    cmd = [
        sys.executable, str(SCRIPT), "--config", str(config), "--paths", str(paths_yaml),
        "--device", "cpu", "--workers", "0",
    ]  # fmt: skip
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf8"
    )
    for line in process.stderr:
        if "fold 0 seed 0: " in line:
            break
    process.send_signal(signum)
    out, err = process.communicate(timeout=120)

    assert process.returncode == EXIT_STOPPED, err
    checkpoint = torch.load(
        tmp_path / "checkpoints" / "005-tiny" / "fold0-seed0" / "last.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["history"][-1]["ended"] == "stopped"
    assert checkpoint["epoch"] < 99
    assert "stopped" in out


@pytest.mark.parametrize(
    ("gpus", "per_rank", "micro_batch", "accumulation"),
    [(1, 12, 2, 6), (2, 6, 2, 3), (3, 4, 2, 2), (4, 3, 1, 3)],
)
def test_the_global_batch_of_12_splits_into_micro_batches_of_at_most_2_on_1_to_4_gpus(
    gpus, per_rank, micro_batch, accumulation
):
    assert batch_plan(12, gpus, max_micro_batch=2) == BatchPlan(per_rank, micro_batch, accumulation)


def test_a_gpu_count_that_does_not_divide_the_global_batch_is_refused():
    with pytest.raises(ValueError, match="5 GPUs"):
        batch_plan(12, 5, max_micro_batch=2)


def _parameters(run_dir: Path) -> dict[str, torch.Tensor]:
    return torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]


def _assert_same_parameters(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> None:
    # Equal up to float summation order: micro-batches and ranks add the gradient in another order.
    assert first.keys() == second.keys()
    for name, tensor in first.items():
        torch.testing.assert_close(second[name], tensor, rtol=1e-4, atol=1e-5, msg=name)


@pytest.fixture(scope="module")
def deterministic_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("deterministic")
    config, paths_yaml = write_experiment(root, DETERMINISTIC)
    cfg, paths = load_config(config), load_paths("synthetic", paths_yaml)
    run_experiment(cfg, root / "whole", paths, CPU, max_micro_batch=4)
    return root, cfg, paths


def test_micro_batches_of_2_with_accumulation_train_as_one_batch_of_4(deterministic_world):
    root, cfg, paths = deterministic_world

    run_experiment(cfg, root / "micro", paths, CPU, max_micro_batch=2)

    _assert_same_parameters(_parameters(root / "whole"), _parameters(root / "micro"))


@pytest.fixture(scope="module")
def four_ranks(deterministic_world):
    # Stopped on one rank after step 1 of epoch 1, resumed on four CPU ranks over gloo, which stand
    # in for GPUs: shards, summed gradients and the agreed stop are the same code as under NCCL.
    # Epoch 1's last batch is short (7 Studies in batches of 4), so rank 3 has no Study in it.
    root, cfg, paths = deterministic_world
    run_dir = root / "four-ranks"
    with _stop_at(run_dir / "STOP", "fold 0 seed 0 epoch 1 step 1/"):
        assert run_experiment(cfg, run_dir, paths, CPU) is None
    report = run_experiment(cfg, run_dir, paths, CPU * 4)
    return root, run_dir, report


def test_a_unit_stopped_on_one_rank_resumes_on_four_at_the_saved_step(four_ranks):
    _, run_dir, report = four_ranks

    history = json.loads((run_dir / "fold0-seed0" / "history.json").read_text(encoding="utf8"))

    assert report is not None
    assert [
        (s["gpus"], s["micro_batch"], s["start_epoch"], s["start_step"], s["ended"]) for s in history
    ] == [
        (["cpu"], 4, 0, 0, "stopped"),
        (["cpu"] * 4, 1, 1, 1, "finished"),
    ]


def test_a_unit_resumed_on_four_ranks_trains_as_one_uninterrupted_on_one(four_ranks):
    root, run_dir, _ = four_ranks

    _assert_same_parameters(_parameters(root / "whole"), _parameters(run_dir))


def test_the_script_logs_progress_to_the_experiment_log(tmp_path):
    config, paths_yaml = write_experiment(tmp_path)
    cmd = [
        sys.executable, str(SCRIPT), "--config", str(config), "--paths", str(paths_yaml),
        "--limit", "2", "--epochs", "1", "--device", "cpu", "--workers", "0",
    ]  # fmt: skip

    result = subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")

    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "logs" / "005-tiny.log").read_text(encoding="utf8").splitlines()
    progress = [line for line in lines if "progress fold 0 seed 0 epoch 0 step 1/1" in line]
    assert len(progress) == 1
    for field in ("loss", "Studies/s", "data wait", "GPU memory", "CPU"):
        assert field in progress[0], field


def test_a_stop_file_stops_every_rank_of_a_two_rank_run_with_a_checkpoint(tmp_path):
    config, paths_yaml = write_experiment(tmp_path, LONG)
    run_dir, log_file = tmp_path / "run", tmp_path / "train.log"

    def stop_after_the_first_epoch():
        while "fold 0 seed 0 epoch 0:" not in (
            log_file.read_text(encoding="utf8") if log_file.exists() else ""
        ):
            time.sleep(0.1)
        (run_dir / "STOP").touch()

    watcher = threading.Thread(target=stop_after_the_first_epoch, daemon=True)
    watcher.start()
    stopped = run_experiment(
        load_config(config), run_dir, load_paths("synthetic", paths_yaml), CPU * 2, log_file=log_file
    )

    assert stopped is None
    checkpoint = torch.load(run_dir / "fold0-seed0" / "last.pt", map_location="cpu", weights_only=False)
    assert (checkpoint["history"][-1]["gpus"], checkpoint["history"][-1]["ended"]) == (
        ["cpu", "cpu"],
        "stopped",
    )
    assert 1 <= checkpoint["epoch"] < 99
