from pathlib import Path

import pandas as pd
import pytest

from rsna.data.raw import slice_paths
from rsna.preprocess.manifest import (
    MANIFEST_COLUMNS,
    build_manifest,
    read_manifest,
    verify_manifest,
    write_manifest,
)

LAYOUT = {
    "train": {
        "1": {"a": {"s1": 10, "s2": 20}, "b": {"s3": 30}},
        "2": {"c": {"s4": 0}},
    },
    "test": {"9": {"z": {"s5": 5}}},
}


def series_table(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["split", "StudyInstanceUID", "SeriesInstanceUID"])


@pytest.fixture
def raw(tmp_path: Path, make_raw_tree) -> Path:
    return make_raw_tree(tmp_path / "raw", LAYOUT)


def test_manifest_has_one_row_per_slice_with_identifiers_relpath_and_size(raw):
    manifest = build_manifest(raw)

    assert list(manifest.columns) == list(MANIFEST_COLUMNS)
    assert manifest.to_dict("records") == [
        {"split": "test", "StudyInstanceUID": "9", "SeriesInstanceUID": "z", "SOPInstanceUID": "s5",
         "relpath": "test_series/9/z/s5.dcm", "size_bytes": 5},
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "a", "SOPInstanceUID": "s1",
         "relpath": "train_series/1/a/s1.dcm", "size_bytes": 10},
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "a", "SOPInstanceUID": "s2",
         "relpath": "train_series/1/a/s2.dcm", "size_bytes": 20},
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "b", "SOPInstanceUID": "s3",
         "relpath": "train_series/1/b/s3.dcm", "size_bytes": 30},
        {"split": "train", "StudyInstanceUID": "2", "SeriesInstanceUID": "c", "SOPInstanceUID": "s4",
         "relpath": "train_series/2/c/s4.dcm", "size_bytes": 0},
    ]  # fmt: skip


def test_second_build_is_identical(raw):
    pd.testing.assert_frame_equal(build_manifest(raw), build_manifest(raw))


def test_non_dcm_files_are_not_slices(raw):
    (raw / "train_series" / "1" / "a" / "notes.txt").write_text("x")
    (raw / "train_series" / "1" / "a" / ".DS_Store").write_bytes(b"")

    manifest = build_manifest(raw)

    assert len(manifest) == 5


def test_missing_split_directory_yields_no_rows_for_it(raw):
    manifest = build_manifest(raw, splits=("train",))

    assert set(manifest["split"]) == {"train"}
    assert len(manifest) == 4


def test_missing_raw_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="raw"):
        build_manifest(tmp_path / "raw")


def test_manifest_round_trips_through_parquet(raw, tmp_path):
    manifest = build_manifest(raw)
    path = tmp_path / "manifest.parquet"

    write_manifest(manifest, path)

    pd.testing.assert_frame_equal(read_manifest(path), manifest)


def test_slice_paths_agree_with_the_manifest_relpath(raw):
    # The manifest is what rsna.data.raw.slice_paths reads; the two layouts must not drift.
    manifest = build_manifest(raw)
    assert slice_paths(raw, manifest, "train", "1", "a") == [raw / "train_series/1/a/s1.dcm",
                                                             raw / "train_series/1/a/s2.dcm"]  # fmt: skip


# --- verifier ---------------------------------------------------------------------------

AGREEING_TABLE = [("train", "1", "a"), ("train", "1", "b"), ("train", "2", "c"), ("test", "9", "z")]


def test_agreeing_inputs_verify_clean(raw):
    report = verify_manifest(build_manifest(raw), series_table(AGREEING_TABLE), expected_files=5)

    assert report.ok
    assert report.total_files == 5
    assert report.expected_files == 5
    assert report.missing_series == []
    assert report.extra_series == []
    assert report.studies_without_series == []


def test_series_in_table_but_absent_on_disk_is_missing(raw):
    table = series_table([*AGREEING_TABLE, ("train", "2", "d")])

    report = verify_manifest(build_manifest(raw), table, expected_files=5)

    assert report.missing_series == [("train", "2", "d")]
    assert not report.ok


def test_series_on_disk_but_not_in_table_is_extra(raw):
    table = series_table([r for r in AGREEING_TABLE if r != ("train", "1", "b")])

    report = verify_manifest(build_manifest(raw), table, expected_files=5)

    assert report.extra_series == [("train", "1", "b")]
    assert report.missing_series == []
    assert report.ok  # extra Series never block; only missing ones do


def test_study_with_every_series_absent_is_listed(raw):
    table = series_table([*AGREEING_TABLE, ("train", "3", "e"), ("train", "3", "f")])

    report = verify_manifest(build_manifest(raw), table, expected_files=5)

    assert report.studies_without_series == [("train", "3")]


def test_file_count_mismatch_is_reported_but_not_blocking(raw):
    report = verify_manifest(build_manifest(raw), series_table(AGREEING_TABLE), expected_files=819_640)

    assert report.total_files == 5
    assert report.expected_files == 819_640
    assert not report.files_match
    assert report.ok


def test_per_series_slice_count_summary(tmp_path, make_raw_tree):
    # Hand-computed over counts [1, 2, 3, 4, 10]: min 1, median 3, p95 8.8 (linear), max 10.
    raw = make_raw_tree(
        tmp_path / "raw",
        {"train": {"1": {f"s{n}": {f"k{i}": 1 for i in range(n)} for n in (1, 2, 3, 4, 10)}}},
    )
    table = series_table([("train", "1", f"s{n}") for n in (1, 2, 3, 4, 10)])

    report = verify_manifest(build_manifest(raw), table, expected_files=20)

    assert report.slices_per_series == {"min": 1, "median": 3.0, "p95": pytest.approx(8.8), "max": 10}


def test_report_formats_the_headline_numbers(raw):
    table = series_table([*AGREEING_TABLE, ("train", "2", "d")])

    text = verify_manifest(build_manifest(raw), table, expected_files=6).format()

    assert "files on disk: 5 (expected 6; MISMATCH)" in text
    assert "Series in table but missing on disk: 1\n  train/2/d" in text
    assert text.endswith("verdict: MISSING SERIES")
