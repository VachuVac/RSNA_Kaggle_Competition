import math

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import ExplicitVRLittleEndian

from rsna.data.raw import slice_path
from rsna.preprocess.manifest import MANIFEST_COLUMNS
from rsna.preprocess.series_headers import read_headers, summarize

AXIAL = [1, 0, 0, 0, 1, 0]
SAGITTAL = [0, 1, 0, 0, 0, -1]  # normal = row x column = (-1, 0, 0)
CORONAL = [1, 0, 0, 0, 0, -1]
OBLIQUE_CORONAL = [math.cos(math.pi / 6), math.sin(math.pi / 6), 0, 0, 0, -1]  # row |x| = 0.866


def write_slices(make_dicom, raw, slices):
    """Write Slices `[(split, Study, Series, SOP, tags)]` under `raw`; return their manifest."""
    rows = []
    for split, study, series, sop, tags in slices:
        path = slice_path(raw, split, study, series, sop)
        tags_with_defaults = {"PatientID": "P1", "ImageOrientationPatient": AXIAL, **tags}
        pixels = np.zeros((4, 6), np.uint16)
        make_dicom(path, pixels, ExplicitVRLittleEndian, SOPInstanceUID=sop, **tags_with_defaults)
        rows.append([split, study, series, sop, path.relative_to(raw).as_posix(), path.stat().st_size])
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


def test_table_has_one_row_per_series_from_its_first_slice(tmp_path, make_dicom):
    manifest = write_slices(
        make_dicom,
        tmp_path,
        [
            ("train", "st1", "se1", "1.1", {}),
            ("train", "st1", "se1", "1.2", {}),
            ("train", "st1", "se2", "2.1", {}),
            ("test", "st2", "se3", "3.1", {}),
        ],
    )

    table = read_headers(tmp_path, manifest)

    assert list(zip(table["SeriesInstanceUID"], table["SOPInstanceUID"], strict=True)) == [
        ("se1", "1.1"),
        ("se2", "2.1"),
        ("se3", "3.1"),
    ]
    assert list(table["split"]) == ["train", "train", "test"]


def test_header_tags_and_orientation_are_read_from_the_slice(tmp_path, make_dicom):
    tags = {
        "PatientID": "P7",
        "Laterality": "R",
        "BodyPartExamined": "KNEE",
        "PatientPosition": "FFS",
        "ImageOrientationPatient": SAGITTAL,
    }
    manifest = write_slices(make_dicom, tmp_path, [("train", "st1", "se1", "1.1", tags)])

    row = read_headers(tmp_path, manifest).iloc[0]

    assert (row["PatientID"], row["Laterality"], row["BodyPartExamined"], row["PatientPosition"]) == (
        "P7",
        "R",
        "KNEE",
        "FFS",
    )
    assert [row[f"iop_{i}"] for i in range(6)] == [0, 1, 0, 0, 0, -1]
    assert pd.isna(row["error"])


def test_header_fields_come_from_a_slice_cut_before_its_pixel_data(tmp_path, make_dicom):
    manifest = write_slices(make_dicom, tmp_path, [("train", "st1", "se1", "1.1", {"PatientID": "P7"})])
    path = tmp_path / manifest["relpath"].iloc[0]
    whole = path.read_bytes()
    path.write_bytes(whole[: whole.rfind(b"\xe0\x7f\x10\x00")])  # the PixelData tag (7FE0,0010)

    row = read_headers(tmp_path, manifest).iloc[0]

    assert row["PatientID"] == "P7"
    assert pd.isna(row["error"])


def test_absent_tag_is_missing_not_an_error(tmp_path, make_dicom):
    manifest = write_slices(make_dicom, tmp_path, [("train", "st1", "se1", "1.1", {})])

    row = read_headers(tmp_path, manifest).iloc[0]

    assert row["Laterality"] is None
    assert pd.isna(row["error"])


def test_unreadable_series_gets_a_row_with_the_error_and_the_rest_are_read(tmp_path, make_dicom):
    manifest = write_slices(
        make_dicom,
        tmp_path,
        [("train", "st1", "se1", "1.1", {}), ("train", "st1", "se2", "2.1", {"PatientID": "P2"})],
    )
    (tmp_path / manifest["relpath"].iloc[0]).unlink()

    table = read_headers(tmp_path, manifest).set_index("SeriesInstanceUID")

    assert table.loc["se1", "error"].startswith("FileNotFoundError")
    assert table.loc["se1", "PatientID"] is None
    assert table.loc["se2", "PatientID"] == "P2"


def test_rows_of_other_splits_are_ignored(tmp_path, make_dicom):
    manifest = write_slices(make_dicom, tmp_path, [("train", "st1", "se1", "1.1", {})])
    reference = pd.DataFrame(
        [["reference", None, None, None, "reference/x.dcm", 1]], columns=manifest.columns
    )

    table = read_headers(tmp_path, pd.concat([manifest, reference], ignore_index=True))

    assert list(table["SeriesInstanceUID"]) == ["se1"]


def header_row(study, series, patient="P1", laterality=None, iop=AXIAL, split="train", error=None):
    return {
        "split": split,
        "StudyInstanceUID": study,
        "SeriesInstanceUID": series,
        "SOPInstanceUID": f"{series}.1",
        "PatientID": patient,
        "Laterality": laterality,
        "BodyPartExamined": "KNEE",
        "PatientPosition": "FFS",
        **{f"iop_{i}": (np.nan if iop is None else float(v)) for i, v in enumerate(iop or [0] * 6)},
        "error": error,
    }


def series_table(planes):
    rows = [{"split": "train", "StudyInstanceUID": st, "SeriesInstanceUID": se, "Anatomical_Plane": p}
            for (st, se), p in planes.items()]  # fmt: skip
    return pd.DataFrame(rows, columns=["split", "StudyInstanceUID", "SeriesInstanceUID", "Anatomical_Plane"])


def test_patient_with_two_studies_is_reported_with_its_study_count():
    headers = pd.DataFrame(
        [
            header_row("st1", "se1", patient="P1"),
            header_row("st1", "se2", patient="P1"),
            header_row("st2", "se3", patient="P1"),
            header_row("st3", "se4", patient="P2"),
        ]
    )

    report = summarize(headers, series_table({}))

    assert report.patients == 2
    assert report.studies_per_patient == {"P1": 2}


def test_laterality_is_counted_per_series_with_missing_values():
    headers = pd.DataFrame(
        [
            header_row("st1", "se1", laterality="L"),
            header_row("st1", "se2", laterality="L"),
            header_row("st2", "se3", laterality="R"),
            header_row("st3", "se4", laterality=None),
        ]
    )

    assert summarize(headers, series_table({})).laterality == {"L": 2, "R": 1, "(none)": 1}


ALIGNMENT_HEADERS = pd.DataFrame(
    [
        header_row("st1", "sag", iop=SAGITTAL),
        header_row("st1", "cor", iop=CORONAL),
        header_row("st1", "obl", iop=OBLIQUE_CORONAL),
        header_row("st1", "none", iop=None),
    ]
)
ALIGNMENT_PLANES = {("st1", "sag"): "Sagittal", ("st1", "cor"): "Coronal", ("st1", "obl"): "Coronal",
                    ("st1", "none"): "Axial"}  # fmt: skip


def alignment():
    report = summarize(ALIGNMENT_HEADERS, series_table(ALIGNMENT_PLANES))
    return report.alignment.set_index(["plane", "axis"])


def test_sagittal_slice_normal_runs_along_left_right():
    sagittal = alignment().loc["Sagittal"]

    assert sagittal.loc["normal", ["series", "closest", "median", "min"]].tolist() == [1, 1, 1, 1]
    assert sagittal.loc["rows", "median"] == 0


def test_coronal_row_direction_is_closest_to_left_right_even_when_oblique():
    coronal = alignment().loc["Coronal"]

    assert coronal.loc["rows", ["series", "closest"]].tolist() == [2, 2]
    assert coronal.loc["normal", "closest"] == 0
    assert coronal.loc["rows", "median"] == pytest.approx((1 + 0.8660254) / 2)
    assert coronal.loc["rows", "min"] == pytest.approx(0.8660254)


def test_series_without_orientation_is_left_out_of_the_alignment():
    assert "Axial" not in alignment().index.get_level_values("plane")


def test_report_text_lists_errors_and_the_patients():
    headers = pd.DataFrame(
        [
            header_row("st1", "se1", patient="P1"),
            header_row("st2", "se2", patient="P1"),
            header_row("st3", "se3", patient=None, iop=None, error="FileNotFoundError: gone"),
        ]
    )

    text = summarize(headers, series_table({("st1", "se1"): "Sagittal"})).to_text()

    assert "Series: 3, read errors: 1" in text
    assert "train/st3/se3: FileNotFoundError: gone" in text
    assert "Patients with more than one Study: 1" in text
    assert "P1: 2 Studies" in text
