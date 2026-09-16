from pathlib import Path

import pandas as pd
import pytest

from rsna.data.raw import series_dir, slice_path, slice_paths

RAW = Path("Z:/share/raw")


def test_train_series_dir():
    assert series_dir(RAW, "train", "1.2.3", "4.5.6") == Path("Z:/share/raw/train_series/1.2.3/4.5.6")


def test_test_series_dir():
    assert series_dir(RAW, "test", "1.2.3", "4.5.6") == Path("Z:/share/raw/test_series/1.2.3/4.5.6")


def test_train_slice_path():
    expected = Path("Z:/share/raw/train_series/1.2.3/4.5.6/7.8.9.dcm")
    assert slice_path(RAW, "train", "1.2.3", "4.5.6", "7.8.9") == expected


def test_test_slice_path():
    expected = Path("Z:/share/raw/test_series/1.2.3/4.5.6/7.8.9.dcm")
    assert slice_path(RAW, "test", "1.2.3", "4.5.6", "7.8.9") == expected


def test_profile_without_raw_data_fails_loudly():
    with pytest.raises(ValueError, match="no Raw Data"):
        slice_path(None, "train", "1.2.3", "4.5.6", "7.8.9")


def test_unknown_split_raises():
    with pytest.raises(ValueError, match="validation"):
        series_dir(RAW, "validation", "1.2.3", "4.5.6")


def test_slice_paths_come_from_manifest(tmp_path):
    manifest = pd.DataFrame(
        {
            "split": ["train", "train", "train", "test"],
            "StudyInstanceUID": ["1", "1", "1", "1"],
            "SeriesInstanceUID": ["a", "a", "b", "a"],
            "SOPInstanceUID": ["s2", "s1", "s3", "s4"],
            "relpath": [
                "train_series/1/a/s2.dcm",
                "train_series/1/a/s1.dcm",
                "train_series/1/b/s3.dcm",
                "test_series/1/a/s4.dcm",
            ],
            "size_bytes": [10, 20, 30, 40],
        }
    )
    # The directory does not exist under tmp_path: listing must not need the filesystem.
    raw = tmp_path / "raw"
    assert slice_paths(raw, manifest, "train", "1", "a") == [
        raw / "train_series/1/a/s1.dcm",
        raw / "train_series/1/a/s2.dcm",
    ]


def test_slice_paths_of_unknown_series_is_empty():
    manifest = pd.DataFrame(
        columns=["split", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "relpath", "size_bytes"]
    )
    assert slice_paths(RAW, manifest, "train", "1", "a") == []
