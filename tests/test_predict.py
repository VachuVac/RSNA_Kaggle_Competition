import logging

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.config import load_paths
from rsna.data import cache
from rsna.data.raw import series_dir, slice_path
from rsna.data.tables import FINDINGS, load_series_table, load_test_study_table
from rsna.data.transform import TransformParams
from rsna.infer.predict import ConstantPredictor, cache_transform_params, predict_submission
from rsna.preprocess.raw_sample import sample_dir

COLUMNS = ["StudyInstanceUID", *FINDINGS]
CONSTANT = (0.25,) * 12
FALLBACK = (0.5,) * 12


def write_series(raw, make_dicom, study, series, values, *, broken=0):
    # `values` are uniform 8x8 Slices 1 mm apart; `broken` more files that are not DICOM.
    for i, value in enumerate(values):
        path = slice_path(raw, "test", study, series, f"{series}.{i}")
        make_dicom(
            path,
            np.full((8, 8), value, dtype=np.uint16),
            ExplicitVRLittleEndian,
            SOPInstanceUID=path.stem,
            ImagePositionPatient=[0, 0, float(i)],
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            PixelSpacing=[1.0, 1.0],
            InstanceNumber=i + 1,
        )
    for i in range(broken):
        path = slice_path(raw, "test", study, series, f"{series}.broken{i}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a dicom file")


def tables(layout):
    # `layout` is `{Study: [Series, ...]}`, in test.csv order.
    studies = pd.DataFrame({"StudyInstanceUID": list(layout)})
    rows = [(study, series, "Sagittal") for study, uids in layout.items() for series in uids]
    series = pd.DataFrame(rows, columns=["StudyInstanceUID", "SeriesInstanceUID", "Anatomical_Plane"])
    return studies, series


def slices_per_series(study, series):
    # A predictor whose output shows what it was given: 0.1 per kept Slice, per Series in order.
    counts = [s.array.shape[0] / 10 for s in series]
    return (counts + [0.0] * 12)[:12]


def row(table, study):
    return table.set_index("StudyInstanceUID").loc[study].tolist()


def test_every_study_gets_a_row_in_test_order(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "2", "2.1", [100, 300])
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300])
    studies, series = tables({"2": ["2.1"], "1": ["1.1"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=ConstantPredictor(CONSTANT),
        fallback=FALLBACK,
        workers=1,
    )

    assert list(result.submission.columns) == COLUMNS
    assert result.submission["StudyInstanceUID"].tolist() == ["2", "1"]
    assert row(result.submission, "1") == list(CONSTANT)


def test_a_study_whose_every_series_is_empty_gets_the_fallback(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [], broken=2)
    write_series(tmp_path, make_dicom, "2", "2.1", [100, 300])
    studies, series = tables({"1": ["1.1"], "2": ["2.1"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=ConstantPredictor(CONSTANT),
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1") == list(FALLBACK)
    assert row(result.submission, "2") == list(CONSTANT)
    reasons = result.studies.set_index("StudyInstanceUID")["fallback_reason"]
    assert "no usable Series" in reasons["1"]
    assert reasons["2"] == ""


def test_a_study_with_an_empty_series_is_predicted_from_the_rest(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [], broken=1)
    write_series(tmp_path, make_dicom, "1", "1.2", [100, 200, 300])
    studies, series = tables({"1": ["1.1", "1.2"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=slices_per_series,
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1")[:2] == [0.3, 0.0]


def test_a_slice_that_fails_to_decode_does_not_lose_its_series(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300], broken=1)
    studies, series = tables({"1": ["1.1"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=slices_per_series,
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1")[0] == 0.2


def test_a_missing_series_directory_does_not_lose_the_study(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.2", [100, 300])
    studies, series = tables({"1": ["1.1", "1.2"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=slices_per_series,
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1")[:2] == [0.2, 0.0]


def test_a_study_without_series_gets_the_fallback(tmp_path):
    studies = pd.DataFrame({"StudyInstanceUID": ["1"]})
    series = pd.DataFrame(columns=["StudyInstanceUID", "SeriesInstanceUID"])

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=ConstantPredictor(CONSTANT),
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1") == list(FALLBACK)


def test_a_predictor_that_raises_gives_the_fallback_and_logs_why(tmp_path, make_dicom, caplog):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300])
    studies, series = tables({"1": ["1.1"]})

    def broken(study, series):
        raise RuntimeError("out of memory")

    with caplog.at_level(logging.WARNING):
        result = predict_submission(
            studies, series, tmp_path, TransformParams(), predictor=broken, fallback=FALLBACK, workers=1
        )

    assert row(result.submission, "1") == list(FALLBACK)
    assert "out of memory" in caplog.text


@pytest.mark.parametrize("output", [(1.5,) * 12, (float("nan"),) * 12, (0.5,) * 11])
def test_a_prediction_outside_the_contract_gives_the_fallback(tmp_path, make_dicom, output):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300])
    studies, series = tables({"1": ["1.1"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=lambda study, series: output,
        fallback=FALLBACK,
        workers=1,
    )

    assert row(result.submission, "1") == list(FALLBACK)


def test_a_fallback_outside_zero_to_one_is_refused(tmp_path):
    studies, series = tables({"1": []})

    with pytest.raises(ValueError, match="fallback"):
        predict_submission(
            studies,
            series,
            tmp_path,
            TransformParams(),
            predictor=slices_per_series,
            fallback=(2.0,) * 12,
            workers=1,
        )


def test_the_predictor_sees_the_series_descriptor(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300])
    studies, series = tables({"1": ["1.1"]})

    def sagittal_only(study, series):
        return [float(all(s.descriptor["Anatomical_Plane"] == "Sagittal" for s in series))] * 12

    result = predict_submission(
        studies, series, tmp_path, TransformParams(), predictor=sagittal_only, fallback=FALLBACK, workers=1
    )

    assert row(result.submission, "1") == [1.0] * 12


def test_timing_is_recorded_per_study(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 300], broken=1)
    write_series(tmp_path, make_dicom, "1", "1.2", [100, 300])
    studies, series = tables({"1": ["1.1", "1.2"]})

    result = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=ConstantPredictor(CONSTANT),
        fallback=FALLBACK,
        workers=1,
    )

    timing = result.studies.set_index("StudyInstanceUID").loc["1"]
    assert (timing["n_series"], timing["n_usable"], timing["n_slices"]) == (2, 2, 5)
    assert min(timing["decode_s"], timing["transform_s"], timing["model_s"]) >= 0.0
    assert result.wall_s > 0.0


def test_process_workers_give_the_same_submission(tmp_path, make_dicom):
    write_series(tmp_path, make_dicom, "1", "1.1", [100, 200, 300])
    write_series(tmp_path, make_dicom, "2", "2.1", [], broken=1)
    write_series(tmp_path, make_dicom, "3", "3.1", [100, 300], broken=1)
    studies, series = tables({"1": ["1.1"], "2": ["2.1"], "3": ["3.1"]})

    one = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=slices_per_series,
        fallback=FALLBACK,
        workers=1,
    )
    two = predict_submission(
        studies,
        series,
        tmp_path,
        TransformParams(),
        predictor=slices_per_series,
        fallback=FALLBACK,
        workers=2,
    )

    pd.testing.assert_frame_equal(one.submission, two.submission)


@pytest.mark.slow
def test_placeholder_test_studies_reach_the_predictor_as_their_cache_arrays():
    paths = load_paths("container")
    sample = sample_dir(paths.cache)
    if not sample.is_dir():
        pytest.skip(f"no Raw Data sample at {sample}")
    directory = cache.version_dir(paths.cache, TransformParams())
    params = cache_transform_params(directory)
    studies = load_test_study_table(paths.tables)
    series = load_series_table(paths.tables).query("split == 'test'")
    assert all(
        series_dir(sample, "test", *ids).is_dir()
        for ids in series[["StudyInstanceUID", "SeriesInstanceUID"]].itertuples(index=False)
    )
    compared = []

    def compare_with_cache(study, given):
        for s in given:
            np.testing.assert_array_equal(s.array, cache.read_array(directory, s.series))
            compared.append(s.series)
        return CONSTANT

    result = predict_submission(
        studies, series, sample, params, predictor=compare_with_cache, fallback=FALLBACK, workers=4
    )

    assert len(result.submission) == len(studies) == 3
    assert sorted(compared) == sorted(series["SeriesInstanceUID"])
    assert (result.studies["fallback_reason"] == "").all()


def test_transform_params_come_from_the_cache_version(tmp_path):
    params = TransformParams(size=128, p_low=1.0)
    cache.write_params(tmp_path, params, git_commit="abc")

    assert cache_transform_params(tmp_path) == params
