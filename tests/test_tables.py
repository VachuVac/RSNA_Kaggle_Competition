from pathlib import Path

import pandas as pd
import pytest

from rsna.data.tables import (
    FINDINGS,
    labelled_prevalence,
    labelled_studies,
    load_series_table,
    load_study_table,
    load_submission_header,
    load_test_study_table,
)


def write_series_csv(tables: Path, name: str, rows: list[tuple[str, str]]) -> None:
    pd.DataFrame(
        {
            "StudyInstanceUID": [r[0] for r in rows],
            "SeriesInstanceUID": [r[1] for r in rows],
            "Fluid_Sensitive": [1] * len(rows),
            "Fat_Suppression": [0] * len(rows),
            "Anatomical_Plane": ["Sagittal"] * len(rows),
        }
    ).to_csv(tables / name, index=False)


def test_series_table_joins_both_splits_with_a_split_column(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a"), ("1", "b")])
    write_series_csv(tmp_path, "test_series.csv", [("9", "z")])

    table = load_series_table(tmp_path)

    assert list(table.columns[:3]) == ["split", "StudyInstanceUID", "SeriesInstanceUID"]
    assert table[["split", "StudyInstanceUID", "SeriesInstanceUID"]].to_dict("records") == [
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "a"},
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "b"},
        {"split": "test", "StudyInstanceUID": "9", "SeriesInstanceUID": "z"},
    ]


def test_series_table_keeps_the_series_descriptor(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a")])
    write_series_csv(tmp_path, "test_series.csv", [])

    table = load_series_table(tmp_path)

    assert table.loc[0, "Anatomical_Plane"] == "Sagittal"


def test_identifiers_are_read_as_strings(tmp_path):
    # UIDs are dotted digits; pandas would otherwise parse "1.2" as a float.
    write_series_csv(tmp_path, "train_series.csv", [("1.20", "3.40")])
    write_series_csv(tmp_path, "test_series.csv", [])

    table = load_series_table(tmp_path)

    assert table.loc[0, "StudyInstanceUID"] == "1.20"
    assert table.loc[0, "SeriesInstanceUID"] == "3.40"


def test_missing_series_csv_raises(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a")])
    with pytest.raises(FileNotFoundError, match="test_series.csv"):
        load_series_table(tmp_path)


def write_study_csv(tables: Path, rows: list[tuple[str, str, float | None]]) -> None:
    frame = pd.DataFrame({"StudyInstanceUID": [r[0] for r in rows], "Report": [r[1] for r in rows]})
    for finding in FINDINGS:
        frame[finding] = [r[2] for r in rows]
    frame.to_csv(tables / "train.csv", index=False)


def test_study_table_reads_identifiers_as_strings_and_keeps_missing_labels(tmp_path):
    write_study_csv(tmp_path, [("1.20", "normal knee", 1.0), ("3.40", "rodilla normal", None)])

    table = load_study_table(tmp_path)

    assert list(table.columns) == ["StudyInstanceUID", "Report", *FINDINGS]
    assert table["StudyInstanceUID"].tolist() == ["1.20", "3.40"]
    assert table.loc[0, "ACL"] == 1.0
    assert pd.isna(table.loc[1, "Fracture"])


def test_missing_train_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.csv"):
        load_study_table(tmp_path)


def test_labelled_studies_have_every_finding_annotated():
    nan = float("nan")
    table = pd.DataFrame(
        {
            "StudyInstanceUID": ["labelled", "report-only", "partial"],
            **{f: [0.0, nan, nan] for f in FINDINGS[:-1]},
            FINDINGS[-1]: [1.0, nan, 0.0],
        }
    )

    assert labelled_studies(table) == {"labelled"}


def test_labelled_prevalence_counts_only_labelled_studies():
    nan = float("nan")
    table = pd.DataFrame(
        {
            "StudyInstanceUID": ["a", "b", "c", "d", "report-only"],
            **{f: [0.0, 0.0, 0.0, 0.0, nan] for f in FINDINGS},
        }
    )
    table.loc[[0, 1, 2], "ACL"] = 1.0
    table.loc[4, "Fracture"] = 1.0

    prevalence = labelled_prevalence(table)

    assert list(prevalence) == list(FINDINGS)
    assert prevalence["ACL"] == 0.75
    assert prevalence["Fracture"] == 0.0


def test_labelled_prevalence_without_a_labelled_study_raises():
    table = pd.DataFrame({"StudyInstanceUID": ["r"], **{f: [float("nan")] for f in FINDINGS}})

    with pytest.raises(ValueError, match="no Labelled Study"):
        labelled_prevalence(table)


def test_test_study_table_keeps_file_order_and_string_identifiers(tmp_path):
    (tmp_path / "test.csv").write_text("StudyInstanceUID\n9.10\n1.20\n", encoding="utf8")

    table = load_test_study_table(tmp_path)

    assert table["StudyInstanceUID"].tolist() == ["9.10", "1.20"]


def test_missing_test_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="test.csv"):
        load_test_study_table(tmp_path)


def test_submission_header_is_read_from_the_sample_submission(tmp_path):
    (tmp_path / "sample_submission.csv").write_text("StudyInstanceUID,ACL,Baker's\n1,0.5,0.5\n")

    assert load_submission_header(tmp_path) == ["StudyInstanceUID", "ACL", "Baker's"]
