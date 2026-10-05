import logging
import math

import numpy as np
import pandas as pd
import pytest
import torch
from pydicom.uid import ExplicitVRLittleEndian

from rsna.config import load_paths
from rsna.data import cache
from rsna.data.dataset import StudyDataset
from rsna.data.raw import slice_path
from rsna.data.tables import FINDINGS, load_series_table
from rsna.data.targets import WEIGHT_COLUMNS
from rsna.data.transform import TransformParams
from rsna.infer.bundle import CHECKPOINTS_DATASET, build_checkpoints_bundle
from rsna.infer.ensemble import FoldEnsemble
from rsna.infer.predict import SeriesInput, predict_submission
from rsna.models.study_model import build_model
from rsna.train.config import dump_config, load_base
from rsna.train.inputs import to_model_input
from rsna.train.run import BEST_FILE, unit_dir

CPU = [torch.device("cpu")]
FALLBACK = (0.5,) * 12


def tiny_config(folds=(0, 1), *, slices=4, max_series=2):
    cfg = load_base()
    cfg["folds"], cfg["seeds"] = list(folds), [0]
    cfg["data"] |= {"targets": "tiny", "slices_per_series": slices, "max_series": max_series}
    cfg["model"] |= {"encoder": "tiny", "pretrained": False, "encoder_chunk": 8, "compile": False}
    cfg["model"] |= {"gru_hidden": 8, "attention_hidden": 4}
    return cfg


def write_run(run_dir, cfg, models):
    # One `best.pt` per unit (fold, seed 0), holding `models[fold]`'s weights.
    dump_config(cfg, run_dir)
    for fold, model in models.items():
        directory = unit_dir(run_dir, fold, 0)
        directory.mkdir(parents=True)
        checkpoint = {"epoch": 2, "step_in_epoch": 4, "model_state_dict": model.state_dict(), "cfg": cfg,
                      "cv_auc": 0.5 + fold / 10, "optimizer_state_dict": {}, "history": []}  # fmt: skip
        torch.save(checkpoint, directory / BEST_FILE)


def constant_model(cfg, probability):
    # finding_weight starts at 0, so the logits are finding_bias whatever the input.
    model = build_model(cfg["model"], None)
    with torch.no_grad():
        model.finding_bias.fill_(math.log(probability / (1 - probability)))
    return model


def random_model(cfg, seed):
    torch.manual_seed(seed)
    model = build_model(cfg["model"], None)
    with torch.no_grad():
        model.finding_weight.normal_()
    return model


def load_ensemble(tmp_path, cfg, models):
    write_run(tmp_path / "run", cfg, models)
    build_checkpoints_bundle([tmp_path / "run"], tmp_path / "bundle")
    return FoldEnsemble.load(tmp_path / "bundle" / CHECKPOINTS_DATASET, CPU)


def series_input(uid, plane, fluid, array):
    descriptor = {"SeriesInstanceUID": uid, "Anatomical_Plane": plane, "Fluid_Sensitive": fluid}
    return SeriesInput(uid, descriptor, array, None)


def ramp(n_slices, offset=0):
    # (S, 8, 8) uint8, Slice i holding offset + i everywhere, so positions show in the values.
    return (np.arange(n_slices, dtype=np.uint8)[:, None, None] + offset).repeat(8, 1).repeat(8, 2)


def test_the_ensemble_averages_the_folds_probabilities(tmp_path):
    cfg = tiny_config()
    ensemble = load_ensemble(tmp_path, cfg, {0: constant_model(cfg, 0.2), 1: constant_model(cfg, 0.6)})

    values = ensemble("1", [series_input("1.1", "Sagittal", 1, ramp(5))])

    np.testing.assert_allclose(values, [0.4] * 12, atol=1e-6)


def test_the_ensemble_matches_the_training_evaluation_of_the_same_arrays(tmp_path):
    # Three Series of two types and max_series 2: the evaluation choice keeps the longest of the
    # first type and the one of the second; K positions resample each to 4 Slices.
    cfg = tiny_config(folds=[0])
    model = random_model(cfg, seed=3)
    arrays = {"1.1": ramp(9), "1.2": ramp(6, offset=50), "1.3": ramp(12, offset=100)}
    planes = {"1.1": ("Sagittal", 1), "1.2": ("Sagittal", 1), "1.3": ("Coronal", 0)}
    directory = cache.version_dir(tmp_path / "cache", TransformParams())
    cache.write_params(directory, TransformParams(), git_commit=None)
    for uid, array in arrays.items():
        cache.write_array(directory, uid, array)
    index = pd.DataFrame({"SeriesInstanceUID": list(arrays), "status": "ok",
                          "n_kept": [len(a) for a in arrays.values()]})  # fmt: skip
    series_table = pd.DataFrame(
        [("1", uid, plane, fluid) for uid, (plane, fluid) in planes.items()],
        columns=["StudyInstanceUID", "SeriesInstanceUID", "Anatomical_Plane", "Fluid_Sensitive"],
    )
    targets = pd.DataFrame({"StudyInstanceUID": ["1"]} | {c: [0.0] for c in [*FINDINGS, *WEIGHT_COLUMNS]})
    dataset = StudyDataset(["1"], series_table, index, directory, targets, slices_per_series=4, max_series=2)
    item = dataset[(0, 0)]
    with torch.no_grad():
        expected = torch.sigmoid(
            model.eval()(
                to_model_input(torch.from_numpy(item["series"])[None]),
                torch.from_numpy(item["series_type"])[None],
                torch.ones((1, len(item["series_ids"])), dtype=torch.bool),
            )
        )[0].numpy()
    ensemble = load_ensemble(tmp_path, cfg, {0: model})

    values = ensemble("1", [series_input(uid, *planes[uid], arrays[uid]) for uid in arrays])

    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)


def test_an_all_empty_study_gets_the_fallback_with_the_ensemble(tmp_path, make_dicom):
    cfg = tiny_config()
    ensemble = load_ensemble(tmp_path, cfg, {0: constant_model(cfg, 0.2), 1: constant_model(cfg, 0.6)})
    raw = tmp_path / "raw"
    for i in range(3):
        path = slice_path(raw, "test", "1", "1.1", f"1.1.{i}")
        make_dicom(path, np.full((8, 8), 100 * (i + 1), np.uint16), ExplicitVRLittleEndian,
                   SOPInstanceUID=path.stem, ImagePositionPatient=[0, 0, float(i)],
                   ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[1.0, 1.0])  # fmt: skip
    broken = slice_path(raw, "test", "2", "2.1", "2.1.0")
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not a dicom file")
    studies = pd.DataFrame({"StudyInstanceUID": ["1", "2"]})
    series = pd.DataFrame({"StudyInstanceUID": ["1", "2"], "SeriesInstanceUID": ["1.1", "2.1"],
                           "Anatomical_Plane": "Sagittal", "Fluid_Sensitive": 1})  # fmt: skip

    result = predict_submission(
        studies, series, raw, TransformParams(), predictor=ensemble, fallback=FALLBACK, workers=1
    )

    table = result.submission.set_index("StudyInstanceUID")
    np.testing.assert_allclose(table.loc["1"].to_numpy(float), [0.4] * 12, atol=1e-6)
    assert table.loc["2"].tolist() == list(FALLBACK)
    assert result.studies.set_index("StudyInstanceUID").loc["2", "fallback_reason"] != ""


def test_runs_trained_on_different_inputs_are_not_bundled_together(tmp_path):
    cfg, other = tiny_config(folds=[0]), tiny_config(folds=[0], slices=6)
    write_run(tmp_path / "005-a", cfg, {0: constant_model(cfg, 0.2)})
    write_run(tmp_path / "006-b", other, {0: constant_model(other, 0.2)})

    with pytest.raises(ValueError, match="slices_per_series"):
        build_checkpoints_bundle([tmp_path / "005-a", tmp_path / "006-b"], tmp_path / "bundle")


def test_runs_with_the_same_inputs_make_one_ensemble(tmp_path):
    cfg = tiny_config(folds=[0])
    write_run(tmp_path / "005-a", cfg, {0: constant_model(cfg, 0.2)})
    write_run(tmp_path / "006-b", cfg, {0: constant_model(cfg, 0.6)})
    build_checkpoints_bundle([tmp_path / "005-a", tmp_path / "006-b"], tmp_path / "bundle")
    ensemble = FoldEnsemble.load(tmp_path / "bundle" / CHECKPOINTS_DATASET, CPU)

    values = ensemble("1", [series_input("1.1", "Sagittal", 1, ramp(5))])

    np.testing.assert_allclose(values, [0.4] * 12, atol=1e-6)


@pytest.mark.slow
def test_the_ensemble_matches_the_smoke_runs_validation_predictions_on_cache_studies(tmp_path):
    # fp16 eager inference against the training code's bf16 compiled evaluation of the same best
    # epoch, on each fold's validation Studies, from the Cache arrays.
    paths = load_paths("container")
    run_dir = paths.checkpoints / "006-smoke-3gpu"
    if not run_dir.is_dir() or not torch.cuda.is_available():
        pytest.skip(f"needs CUDA and the smoke run at {run_dir}")
    marker = build_checkpoints_bundle([run_dir], tmp_path)
    ensemble = FoldEnsemble.load(tmp_path / CHECKPOINTS_DATASET, [torch.device("cuda", 0)])
    directory = cache.version_dir(paths.cache, TransformParams())
    ok = cache.read_index(directory).query("status == 'ok'")["SeriesInstanceUID"]
    series = load_series_table(paths.tables).query("split == 'train'")
    series = series[series["SeriesInstanceUID"].isin(set(ok))]
    worst = 0.0
    for position, unit in enumerate(marker["units"]):
        epoch_file = (
            unit_dir(run_dir, unit["fold"], unit["seed"])
            / "predictions"
            / f"epoch-{unit['epoch']:03d}.parquet"
        )
        expected = pd.read_parquet(epoch_file)
        for row in expected.to_dict("records"):
            study = row["StudyInstanceUID"]
            given = [
                SeriesInput(
                    s["SeriesInstanceUID"], s, cache.read_array(directory, s["SeriesInstanceUID"]), None
                )
                for s in series[series["StudyInstanceUID"] == study].to_dict("records")
            ]
            got = ensemble.unit_probabilities(given)[position]
            want = np.array([row[f] for f in FINDINGS])
            worst = max(worst, float(np.abs(got - want).max()))
    logging.getLogger(__name__).info("largest difference %.5f", worst)
    assert worst < 0.005, f"largest difference {worst:.5f}"
