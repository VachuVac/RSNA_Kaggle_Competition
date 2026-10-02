import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.config import load_paths
from rsna.preprocess.raw_sample import read_index, sample_dir
from rsna.preprocess.slice_headers import inspect_slice, sibling_sop

# 4 x 6 Slice: 24 pixels, 48 bytes at 16 bits allocated.
EIGHT_BIT = np.arange(10, 34, dtype=np.uint8).reshape(4, 6)


@pytest.fixture
def half_length_slice(tmp_path, make_dicom):
    return make_dicom(
        tmp_path / "half.dcm",
        np.zeros((4, 6), np.uint16),
        ExplicitVRLittleEndian,
        PixelData=EIGHT_BIT.tobytes(),
    )


def test_matching_slice_declares_the_bytes_it_holds(tmp_path, make_dicom):
    path = make_dicom(tmp_path / "ok.dcm", np.full((4, 6), 4095, np.uint16), ExplicitVRLittleEndian)

    header = inspect_slice(path)

    assert (header.declared_bytes, header.element_length, header.value_bytes) == (48, 48, 48)
    assert header.verdict == "matches"


def test_half_length_slice_is_a_short_element_not_a_truncated_file(half_length_slice):
    header = inspect_slice(half_length_slice)

    assert (header.declared_bytes, header.element_length, header.value_bytes) == (48, 24, 24)
    assert header.verdict == "short element: exactly half the declared length"


def test_half_length_slice_gets_an_eight_bit_reading(half_length_slice):
    eight_bit = inspect_slice(half_length_slice).readings[0]

    assert (eight_bit.dtype, eight_bit.shape, eight_bit.minimum, eight_bit.maximum) == (
        "uint8",
        (4, 6),
        10,
        33,
    )
    assert eight_bit.mean == pytest.approx(21.5)


def test_half_length_slice_gets_a_sixteen_bit_reading(half_length_slice):
    sixteen_bit = inspect_slice(half_length_slice).readings[1]

    # Little-endian pairs (10, 11) -> 11 * 256 + 10 = 2826 ... (32, 33) -> 33 * 256 + 32 = 8480.
    assert (sixteen_bit.dtype, sixteen_bit.shape, sixteen_bit.minimum, sixteen_bit.maximum) == (
        "uint16",
        (2, 6),
        2826,
        8480,
    )


def test_matching_slice_gets_no_readings(tmp_path, make_dicom):
    path = make_dicom(tmp_path / "ok.dcm", np.zeros((4, 6), np.uint16), ExplicitVRLittleEndian)

    assert inspect_slice(path).readings == ()


def test_twelve_bit_data_keeps_its_odd_bytes_below_sixteen(tmp_path, make_dicom):
    path = make_dicom(tmp_path / "ok.dcm", np.full((4, 6), 4095, np.uint16), ExplicitVRLittleEndian)

    assert inspect_slice(path).odd_byte_max == 15


def test_file_cut_inside_the_pixel_data_is_a_truncated_file(tmp_path, make_dicom):
    whole = make_dicom(tmp_path / "ok.dcm", np.zeros((4, 6), np.uint16), ExplicitVRLittleEndian)
    cut = tmp_path / "cut.dcm"
    cut.write_bytes(whole.read_bytes()[:-24])

    header = inspect_slice(cut)

    assert (header.element_length, header.value_bytes) == (48, 24)
    assert header.verdict == "truncated file: fewer bytes than the element's length field"


def test_header_reports_bits_and_manufacturer(tmp_path, make_dicom):
    path = make_dicom(
        tmp_path / "ok.dcm", np.zeros((4, 6), np.uint16), ExplicitVRLittleEndian, Manufacturer="ACME"
    )

    header = inspect_slice(path).header

    assert (header["BitsAllocated"], header["BitsStored"], header["Manufacturer"]) == ("16", "12", "ACME")
    assert header["NumberOfFrames"] is None


def test_report_text_carries_lengths_and_file_size(half_length_slice):
    header = inspect_slice(half_length_slice)

    text = header.to_text("target")

    assert f"file_bytes: {half_length_slice.stat().st_size}" in text
    assert "declared_bytes: 48" in text
    assert "value_bytes: 24" in text


SERIES_MANIFEST = pd.DataFrame(
    {
        "split": ["train"] * 3 + ["train"],
        "StudyInstanceUID": ["st"] * 3 + ["st"],
        "SeriesInstanceUID": ["se"] * 3 + ["other"],
        "SOPInstanceUID": ["c", "a", "b", "d"],
    }
)


def test_sibling_is_the_next_sop_of_the_series():
    assert sibling_sop(SERIES_MANIFEST, "train", "st", "se", "a") == "b"


def test_sibling_of_the_last_sop_is_the_previous_one():
    assert sibling_sop(SERIES_MANIFEST, "train", "st", "se", "c") == "b"


def test_series_with_one_slice_has_no_sibling():
    assert sibling_sop(SERIES_MANIFEST, "train", "st", "other", "d") is None


def test_sop_outside_the_series_raises():
    with pytest.raises(KeyError):
        sibling_sop(SERIES_MANIFEST, "train", "st", "se", "d")


@pytest.mark.slow
def test_raw_data_sample_slices_match_their_headers():
    sample = sample_dir(load_paths("container").cache)
    index = read_index(sample)
    slices = index[index["split"] == "train"].head(5)
    if slices.empty:
        pytest.skip("no Raw Data sample")

    verdicts = {inspect_slice(sample / relpath).verdict for relpath in slices["relpath"]}

    assert verdicts == {"matches"}
