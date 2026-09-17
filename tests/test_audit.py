import numpy as np
import pandas as pd
import pytest

from rsna.data.audit import audit_tables
from rsna.data.tables import FINDINGS

EN = "The knee is normal and the meniscus is intact."
ES = "Rotura del menisco interno con derrame sin edema."


def study_table() -> pd.DataFrame:
    frame = pd.DataFrame({"StudyInstanceUID": ["1", "2", "3", "4"], "Report": [EN, EN, ES, ES]})
    for finding in FINDINGS:
        frame[finding] = [1.0 if finding == "ACL" else 0.0, 0.0, np.nan, np.nan]
    return frame


def series_table() -> pd.DataFrame:
    rows = [
        ("train", "1", "a", 1, "Sagittal"), ("train", "1", "b", 0, "Coronal"),
        ("train", "2", "c", 1, "Sagittal"), ("train", "2", "d", 1, "Axial"),
        ("train", "2", "e", 0, "Coronal"),
        ("train", "3", "f", 0, "Sagittal"),
        ("train", "4", "g", 1, "Sagittal"), ("train", "4", "h", 1, "Coronal"),
        ("test", "9", "z", 1, "Sagittal"),
    ]  # fmt: skip
    columns = ["split", "StudyInstanceUID", "SeriesInstanceUID", "Fluid_Sensitive", "Anatomical_Plane"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["Fat_Suppression"] = frame["Fluid_Sensitive"]
    return frame


def manifest() -> pd.DataFrame:
    slices = {"a": 2, "b": 4, "c": 3, "d": 3, "e": 3, "f": 3, "g": 3, "h": 3}
    study_of = {"a": "1", "b": "1", "c": "2", "d": "2", "e": "2", "f": "3", "g": "4", "h": "4"}
    rows = [
        ("train", study_of[series], series, f"{series}{i}", 1000)
        for series, n in slices.items()
        for i in range(n)
    ]
    rows[0] = ("train", "1", "a", "a0", 5000)
    rows.append(("test", "9", "z", "z0", 7000))
    return pd.DataFrame(
        rows, columns=["split", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "size_bytes"]
    )


@pytest.fixture
def audit():
    return audit_tables(study_table(), series_table(), manifest())


def test_study_counts_split_labelled_from_report_only(audit):
    assert audit.studies == {
        "train Studies (train.csv)": 4,
        "Labelled Studies": 2,
        "Report-only Studies": 2,
        "partially labelled Studies": 0,
        "train Studies (train_series.csv)": 4,
        "train Series": 8,
        "test Studies (test_series.csv)": 1,
        "test Series": 1,
    }


def test_finding_prevalence_is_among_labelled_studies_only(audit):
    assert audit.finding_prevalence.loc["ACL"].to_dict() == {"positives": 1, "prevalence": 0.5}
    assert audit.finding_prevalence.loc["Fracture"].to_dict() == {"positives": 0, "prevalence": 0.0}
    assert list(audit.finding_prevalence.index) == list(FINDINGS)


def test_series_per_study_counts_studies_by_series_count_and_split(audit):
    assert audit.series_per_study["train"].to_dict() == {1: 1, 2: 2, 3: 1}
    assert audit.series_per_study["test"].to_dict() == {1: 1, 2: 0, 3: 0}


def test_plane_by_contrast_counts_train_series(audit):
    assert audit.plane_contrast.loc["Sagittal"].to_dict() == {0: 1, 1: 3}
    assert audit.plane_contrast.loc["Coronal"].to_dict() == {0: 2, 1: 1}
    assert audit.plane_contrast.loc["Axial"].to_dict() == {0: 0, 1: 1}
    assert audit.fat_suppression_equals_fluid_sensitive is True


def test_report_languages_are_counted(audit):
    assert audit.languages.to_dict() == {"en": 2, "es": 2}


def test_slices_per_series_quantiles_cover_train_series(audit):
    assert audit.slices_per_series == pytest.approx(
        {"min": 2, "p5": 2.35, "median": 3, "mean": 3, "p95": 3.65, "max": 4}
    )


def test_slices_per_series_by_plane(audit):
    by_plane = audit.slices_per_plane
    assert by_plane.loc["Sagittal", ["min", "median", "max"]].to_dict() == {"min": 2, "median": 3, "max": 3}
    assert by_plane.loc["Coronal", ["min", "median", "max"]].to_dict() == {"min": 3, "median": 3, "max": 4}
    assert by_plane.loc["Axial", "Series"] == 1


def test_bytes_per_slice_over_train_slices(audit):
    assert audit.bytes_per_slice["min"] == 1000
    assert audit.bytes_per_slice["median"] == 1000
    assert audit.bytes_per_slice["mean"] == pytest.approx(28000 / 24)
    assert audit.bytes_per_slice["max"] == 5000
    assert audit.train_bytes == 28000


def test_markdown_report_carries_every_section(audit):
    text = audit.to_markdown()
    for heading in [
        "### Studies", "### Finding prevalence", "### Series per Study", "### Plane and contrast",
        "### Report languages", "### Slices per Series", "### Bytes per Slice",
    ]:  # fmt: skip
        assert heading in text
    assert "| Labelled Studies | 2 |" in text
