from pathlib import Path

import pandas as pd
import pytest

from rsna.data.tables import (
    FINDINGS,
    assign_folds,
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


def study_table_with(labelled: list[str], report_only: list[str]) -> pd.DataFrame:
    studies = [*labelled, *report_only]
    values = [0.0] * len(labelled) + [float("nan")] * len(report_only)
    return pd.DataFrame({"StudyInstanceUID": studies, **{f: values for f in FINDINGS}})


def header_table_for(patients: dict[str, str]) -> pd.DataFrame:
    """Two header rows (two Series) per Study, both with the Study's `PatientID`."""
    rows = [
        {
            "split": "train",
            "StudyInstanceUID": study,
            "SeriesInstanceUID": f"{study}.{i}",
            "PatientID": patient,
        }
        for study, patient in patients.items()
        for i in range(2)
    ]
    return pd.DataFrame(rows)


def fold_of(folds: pd.DataFrame) -> dict[str, int]:
    return dict(zip(folds["StudyInstanceUID"], folds["fold"], strict=True))


def test_folds_cover_every_study_once_with_five_folds():
    studies = [f"s{i}" for i in range(23)]
    table = study_table_with(studies[:7], studies[7:])

    folds = assign_folds(table, header_table_for({s: f"p{s}" for s in studies}), seed=0)

    assert list(folds.columns) == ["StudyInstanceUID", "fold"]
    assert list(folds["StudyInstanceUID"]) == studies
    assert set(folds["fold"]) == {0, 1, 2, 3, 4}
    assert folds["fold"].value_counts().max() - folds["fold"].value_counts().min() <= 1


def test_studies_of_one_patient_share_a_fold():
    studies = [f"s{i}" for i in range(30)]
    patients = {s: f"p{s}" for s in studies}
    patients.update({"s0": "twice", "s17": "twice", "s3": "thrice", "s11": "thrice", "s29": "thrice"})
    table = study_table_with(studies[:10], studies[10:])

    for seed in range(5):
        fold = fold_of(assign_folds(table, header_table_for(patients), seed=seed))
        assert fold["s0"] == fold["s17"]
        assert fold["s3"] == fold["s11"] == fold["s29"]


def test_labelled_studies_per_fold_differ_by_at_most_one():
    studies = [f"s{i}" for i in range(80)]
    patients = {s: f"p{s}" for s in studies}
    patients.update({"s40": "shared", "s41": "shared"})
    table = study_table_with(studies[:13], studies[13:])

    for seed in range(5):
        fold = fold_of(assign_folds(table, header_table_for(patients), seed=seed))
        counts = [sum(fold[s] == k for s in studies[:13]) for k in range(5)]
        assert max(counts) - min(counts) <= 1, counts


def test_same_inputs_and_seed_give_the_same_folds():
    studies = [f"s{i}" for i in range(40)]
    table = study_table_with(studies[:9], studies[9:])
    headers = header_table_for({s: f"p{s}" for s in studies})

    first = assign_folds(table, headers, seed=3)
    shuffled_table = table.sample(frac=1, random_state=1).reset_index(drop=True)
    again = assign_folds(shuffled_table, headers.sample(frac=1, random_state=2), seed=3)

    assert fold_of(first) == fold_of(again)


def test_another_seed_gives_other_folds():
    studies = [f"s{i}" for i in range(40)]
    table = study_table_with(studies[:9], studies[9:])
    headers = header_table_for({s: f"p{s}" for s in studies})

    assert fold_of(assign_folds(table, headers, seed=3)) != fold_of(assign_folds(table, headers, seed=4))


def test_folds_ignore_training_targets_beyond_the_labelled_set():
    studies = [f"s{i}" for i in range(20)]
    table = study_table_with(studies[:6], studies[6:])
    headers = header_table_for({s: f"p{s}" for s in studies})
    relabelled = table.copy()
    relabelled.loc[:5, "ACL"] = 1.0
    relabelled["Report"] = "text"

    assert fold_of(assign_folds(table, headers, seed=0)) == fold_of(assign_folds(relabelled, headers, seed=0))


def test_folds_without_a_header_table_are_refused():
    table = study_table_with(["a"], ["b", "c"])
    empty = header_table_for({}).reindex(
        columns=["split", "StudyInstanceUID", "SeriesInstanceUID", "PatientID"]
    )

    with pytest.raises(ValueError, match="header table"):
        assign_folds(table, empty, seed=0)


def test_a_study_missing_from_the_header_table_is_refused():
    table = study_table_with(["a"], ["b", "c"])
    headers = header_table_for({"a": "p1", "b": "p2"})

    with pytest.raises(ValueError, match=r"no PatientID.*\['c'\]"):
        assign_folds(table, headers, seed=0)


def test_a_study_whose_header_rows_lack_a_patient_id_is_refused():
    table = study_table_with(["a"], ["b"])
    headers = header_table_for({"a": "p1", "b": "p2"})
    headers.loc[headers["StudyInstanceUID"] == "b", "PatientID"] = None

    with pytest.raises(ValueError, match=r"no PatientID.*\['b'\]"):
        assign_folds(table, headers, seed=0)


def test_a_study_with_two_patient_ids_is_refused():
    table = study_table_with(["a"], ["b"])
    headers = header_table_for({"a": "p1", "b": "p2"})
    headers.loc[1, "PatientID"] = "p9"

    with pytest.raises(ValueError, match=r"more than one PatientID.*\['a'\]"):
        assign_folds(table, headers, seed=0)
