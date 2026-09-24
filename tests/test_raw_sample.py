from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian, JPEG2000Lossless

from rsna.preprocess.raw_sample import (
    choose_studies,
    copy_sample,
    index_sample,
    plan_sample,
    read_index,
    sample_dir,
    write_index,
)

MANIFEST_COLUMNS = [
    "split",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "relpath",
    "size_bytes",
]


def manifest_of(slices):
    """`slices`: (split, Study, Series, SOP, size_bytes); relpath follows the Raw Data layout."""
    rows = [
        (split, study, series, sop, f"{split}_series/{study}/{series}/{sop}.dcm", size)
        for split, study, series, sop, size in slices
    ]
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def study(split, uid, n_series, slice_bytes):
    return [(split, uid, f"{uid}.{i}", f"{uid}.{i}.1", slice_bytes) for i in range(n_series)]


def test_sample_holds_every_test_study_and_the_smallest_labelled_train_studies():
    manifest = manifest_of(
        study("test", "t1", 1, 10)
        + study("test", "t2", 1, 10)
        + study("train", "big", 2, 500)
        + study("train", "small", 2, 100)
        + study("train", "mid", 2, 200)
        + study("train", "unlabelled", 2, 1)
    )

    chosen = choose_studies(manifest, labelled={"big", "small", "mid"}, n_train=2, min_series=2)

    assert chosen == [("test", "t1"), ("test", "t2"), ("train", "small"), ("train", "mid")]


def test_train_studies_with_too_few_series_are_passed_over():
    manifest = manifest_of(study("train", "one-series", 1, 1) + study("train", "two-series", 2, 100))

    chosen = choose_studies(manifest, labelled={"one-series", "two-series"}, n_train=1, min_series=2)

    assert chosen == [("train", "two-series")]


def test_plan_keeps_the_raw_data_layout(tmp_path):
    manifest = manifest_of(study("train", "s", 1, 7) + study("train", "other", 1, 7))
    raw = tmp_path / "raw"

    plan = plan_sample(manifest, [("train", "s")], raw, references=[])

    assert plan["relpath"].tolist() == ["train_series/s/s.0/s.0.1.dcm"]
    assert plan["source"].tolist() == [str(raw / "train_series/s/s.0/s.0.1.dcm")]
    assert plan["size_bytes"].tolist() == [7]


def test_plan_puts_reference_files_apart_from_the_raw_data_layout(tmp_path):
    reference = tmp_path / "JPEG-LL.dcm"
    reference.write_bytes(b"\0" * 5)

    plan = plan_sample(manifest_of([]), [], tmp_path / "raw", references=[reference])

    row = plan.iloc[0]
    assert (row["relpath"], row["split"], row["source"], row["size_bytes"]) == (
        "reference/JPEG-LL.dcm",
        "reference",
        str(reference),
        5,
    )


def plan_of(tmp_path, sizes):
    sources = []
    for i, size in enumerate(sizes):
        source = tmp_path / "src" / f"{i}.dcm"
        source.parent.mkdir(exist_ok=True)
        source.write_bytes(b"\1" * size)
        sources.append(source)
    return plan_sample(manifest_of([]), [], tmp_path / "raw", references=sources)


def test_copy_refuses_a_sample_over_the_cap_before_copying_anything(tmp_path):
    plan = plan_of(tmp_path, [6, 6])
    dest = tmp_path / "raw-sample"

    with pytest.raises(ValueError, match="12 bytes"):
        copy_sample(plan, dest, max_bytes=11)
    assert not dest.exists()


def test_copy_writes_every_planned_file(tmp_path):
    plan = plan_of(tmp_path, [3, 4])
    dest = tmp_path / "raw-sample"

    assert copy_sample(plan, dest, max_bytes=100) == 2
    assert (dest / "reference/1.dcm").read_bytes() == b"\1" * 4


def test_copy_again_copies_nothing(tmp_path):
    plan = plan_of(tmp_path, [3, 4])
    dest = tmp_path / "raw-sample"
    copy_sample(plan, dest, max_bytes=100)

    assert copy_sample(plan, dest, max_bytes=100) == 0


def test_copy_replaces_a_truncated_file(tmp_path):
    plan = plan_of(tmp_path, [3])
    dest = tmp_path / "raw-sample"
    (dest / "reference").mkdir(parents=True)
    (dest / "reference/0.dcm").write_bytes(b"\1")

    assert copy_sample(plan, dest, max_bytes=100) == 1
    assert (dest / "reference/0.dcm").stat().st_size == 3


def test_index_reads_the_transfer_syntax_of_every_copied_slice(tmp_path, make_dicom):
    pixels = np.zeros((64, 64), dtype=np.uint16)
    sources = [
        make_dicom(tmp_path / "src" / "a.dcm", pixels, ExplicitVRLittleEndian),
        make_dicom(tmp_path / "src" / "b.dcm", pixels, JPEG2000Lossless),
    ]
    plan = plan_sample(manifest_of([]), [], tmp_path / "raw", references=sources)
    dest = tmp_path / "raw-sample"
    copy_sample(plan, dest, max_bytes=10**6)

    index = index_sample(plan, dest)

    assert "source" not in index.columns
    assert dict(zip(index["relpath"], index["transfer_syntax"], strict=True)) == {
        "reference/a.dcm": "1.2.840.10008.1.2.1",
        "reference/b.dcm": "1.2.840.10008.1.2.4.90",
    }


def test_index_round_trips(tmp_path):
    index = pd.DataFrame({"relpath": ["reference/a.dcm"], "transfer_syntax": ["1.2.840.10008.1.2"]})

    write_index(index, tmp_path)

    pd.testing.assert_frame_equal(read_index(tmp_path), index)


def test_missing_index_reads_as_an_empty_sample(tmp_path):
    index = read_index(tmp_path / "absent")

    assert index.empty and {"relpath", "transfer_syntax"} <= set(index.columns)


def test_sample_dir_is_in_the_cache():
    assert sample_dir(Path("/cache")) == Path("/cache/raw-sample")
