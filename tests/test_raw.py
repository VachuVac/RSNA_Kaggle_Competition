from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless

from rsna.data.raw import decode_slice, read_header, read_transfer_syntax, series_dir, slice_path, slice_paths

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


PIXELS = (
    np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 7
) % 4096  # 12 bits stored; OpenJPEG fails on 16 × 16


@pytest.mark.parametrize("syntax", [ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless])
def test_decoded_slice_holds_the_stored_values(tmp_path, make_dicom, syntax):
    path = make_dicom(tmp_path / "s.dcm", PIXELS, syntax)
    decoded = decode_slice(path)
    assert decoded.dtype == np.uint16
    np.testing.assert_array_equal(decoded, PIXELS)


def test_transfer_syntax_is_read_from_the_file_meta(tmp_path, make_dicom):
    path = make_dicom(tmp_path / "s.dcm", PIXELS, JPEG2000Lossless)
    assert read_transfer_syntax(path) == "1.2.840.10008.1.2.4.90"


@pytest.mark.parametrize("syntax", [ExplicitVRLittleEndian, JPEG2000Lossless])
def test_slice_decoded_from_its_header_holds_the_stored_values(tmp_path, make_dicom, syntax):
    path = make_dicom(tmp_path / "s.dcm", PIXELS, syntax)
    np.testing.assert_array_equal(decode_slice(read_header(path)), PIXELS)
