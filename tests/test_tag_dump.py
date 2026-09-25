from pathlib import Path

import numpy as np
import pandas as pd
from pydicom import dcmread
from pydicom.uid import ExplicitVRLittleEndian

from rsna.preprocess.tag_dump import KEY_TAGS, count_tags


def write_slice(make_dicom, root: Path, relpath: str, **attributes) -> None:
    path = make_dicom(root / relpath, np.zeros((2, 3), np.uint16), ExplicitVRLittleEndian)
    ds = dcmread(path)
    for keyword, value in attributes.items():
        setattr(ds, keyword, value)
    ds.save_as(path, enforce_file_format=True)


def index_of(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["split", "relpath"])


def presence(census, keyword: str) -> tuple[int, int, int]:
    row = census.tags.set_index("keyword").loc[keyword]
    return int(row["train"]), int(row["test"]), int(row["total"])


def test_tag_counts_slices_carrying_it_per_split(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", InstanceNumber=1, PixelSpacing=[0.5, 0.5])
    write_slice(make_dicom, tmp_path, "train_series/1/a/s2.dcm", InstanceNumber=2)
    write_slice(make_dicom, tmp_path, "test_series/9/z/s3.dcm", PixelSpacing=[0.4, 0.4])
    index = index_of(
        [
            ("train", "train_series/1/a/s1.dcm"),
            ("train", "train_series/1/a/s2.dcm"),
            ("test", "test_series/9/z/s3.dcm"),
        ]
    )

    census = count_tags(tmp_path, index)

    assert presence(census, "InstanceNumber") == (2, 0, 2)
    assert presence(census, "PixelSpacing") == (1, 1, 2)
    assert presence(census, "Rows") == (2, 1, 3)


def test_slices_are_counted_per_split(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm")
    write_slice(make_dicom, tmp_path, "train_series/1/a/s2.dcm")
    write_slice(make_dicom, tmp_path, "test_series/9/z/s3.dcm")
    index = index_of(
        [
            ("train", "train_series/1/a/s1.dcm"),
            ("train", "train_series/1/a/s2.dcm"),
            ("test", "test_series/9/z/s3.dcm"),
        ]
    )

    census = count_tags(tmp_path, index)

    assert census.n_slices == {"train": 2, "test": 1, "total": 3}


def test_file_meta_tags_are_counted(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm")

    census = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")]))

    assert presence(census, "TransferSyntaxUID") == (1, 0, 1)


def test_an_empty_value_is_present_but_has_no_value(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", PixelSpacing=[0.5, 0.5])
    write_slice(make_dicom, tmp_path, "train_series/1/a/s2.dcm", PixelSpacing=None)
    index = index_of([("train", "train_series/1/a/s1.dcm"), ("train", "train_series/1/a/s2.dcm")])

    census = count_tags(tmp_path, index)

    row = census.tags.set_index("keyword").loc["PixelSpacing"]
    assert (row["total"], row["with_value"]) == (2, 1)


def test_verdict_counts_an_empty_value_as_absent(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", PixelSpacing=None)

    verdicts = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")])).verdicts()

    assert verdicts["PixelSpacing"] == "none"


def test_tags_carry_hex_tag_and_vr(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", PixelSpacing=[0.5, 0.5])

    census = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")]))

    row = census.tags.set_index("keyword").loc["PixelSpacing"]
    assert (row["tag"], row["vr"]) == ("(0028,0030)", "DS")


def test_pixel_data_counts_as_a_tag(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm")

    census = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")]))

    assert "PixelData" in set(census.tags["keyword"])


def test_tags_are_sorted_by_tag(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", PixelSpacing=[0.5, 0.5], InstanceNumber=1)

    census = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")]))

    assert list(census.tags["tag"]) == sorted(census.tags["tag"])


def test_reference_files_are_left_out(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm")
    write_slice(make_dicom, tmp_path, "reference/other.dcm", PatientName="Reference^Only")
    index = index_of([("train", "train_series/1/a/s1.dcm"), ("reference", "reference/other.dcm")])

    census = count_tags(tmp_path, index)

    assert census.n_slices == {"train": 1, "test": 0, "total": 1}
    assert "PatientName" not in set(census.tags["keyword"])


def test_verdict_says_all_some_or_none_for_every_key_tag(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", InstanceNumber=1, PixelSpacing=[0.5, 0.5])
    write_slice(make_dicom, tmp_path, "train_series/1/a/s2.dcm", PixelSpacing=[0.5, 0.5])
    index = index_of([("train", "train_series/1/a/s1.dcm"), ("train", "train_series/1/a/s2.dcm")])

    verdicts = count_tags(tmp_path, index).verdicts()

    assert list(verdicts) == list(KEY_TAGS)
    assert verdicts["PixelSpacing"] == "all"
    assert verdicts["InstanceNumber"] == "some"
    assert verdicts["ImagePositionPatient"] == "none"


def test_markdown_lists_every_tag_with_its_counts(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", InstanceNumber=1)

    markdown = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")])).to_markdown()

    assert "| (0020,0013) | InstanceNumber | IS | 1 | 0 | 1 | 1 |" in markdown


def test_markdown_gives_a_verdict_for_every_key_tag(tmp_path, make_dicom):
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm", InstanceNumber=1)

    markdown = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")])).to_markdown()

    assert "| ImagePositionPatient | none | 0 | 0 |" in markdown
    assert "| InstanceNumber | all | 1 | 1 |" in markdown


def test_private_tags_are_counted_without_a_keyword(tmp_path, make_dicom):
    path = tmp_path / "train_series/1/a/s1.dcm"
    write_slice(make_dicom, tmp_path, "train_series/1/a/s1.dcm")
    ds = dcmread(path)
    ds.add_new(0x00190010, "LO", "VENDOR")
    ds.save_as(path, enforce_file_format=True)

    census = count_tags(tmp_path, index_of([("train", "train_series/1/a/s1.dcm")]))

    row = census.tags.set_index("tag").loc["(0019,0010)"]
    assert (row["keyword"], row["total"]) == ("(private)", 1)
