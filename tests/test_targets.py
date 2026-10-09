import numpy as np
import pandas as pd
import pytest

from rsna.data.tables import FINDINGS
from rsna.data.targets import (
    LABELLED_ONLY,
    WEIGHT_COLUMNS,
    derived_source,
    differences,
    labelled_only_targets,
    load_targets,
    trained_studies,
    validate_targets,
    write_targets,
)


def study_table(labelled: dict[str, float], report_only: list[str]) -> pd.DataFrame:
    """A `train.csv`-shaped Study table: each Labelled Study gets `value` for every Finding."""
    rows = [{"StudyInstanceUID": s, "Report": "r", **dict.fromkeys(FINDINGS, v)} for s, v in labelled.items()]
    rows += [{"StudyInstanceUID": s, "Report": "r", **dict.fromkeys(FINDINGS, np.nan)} for s in report_only]
    return pd.DataFrame(rows)


@pytest.fixture
def studies() -> pd.DataFrame:
    return study_table({"1.1": 1.0, "1.2": 0.0}, ["2.1", "2.2", "2.3"])


def test_labelled_only_has_one_row_per_train_study(studies):
    targets = labelled_only_targets(studies)

    assert sorted(targets["StudyInstanceUID"]) == ["1.1", "1.2", "2.1", "2.2", "2.3"]


def test_labelled_only_takes_annotation_values_with_weight_1(studies):
    targets = labelled_only_targets(studies).set_index("StudyInstanceUID")

    assert targets.loc["1.1", list(FINDINGS)].tolist() == [1.0] * 12
    assert targets.loc["1.2", list(FINDINGS)].tolist() == [0.0] * 12
    assert targets.loc[["1.1", "1.2"], list(WEIGHT_COLUMNS)].to_numpy().tolist() == [[1.0] * 12] * 2
    assert targets.loc[["1.1", "1.2"], "source"].tolist() == ["annotation", "annotation"]


def test_labelled_only_gives_report_only_studies_weight_0(studies):
    targets = labelled_only_targets(studies).set_index("StudyInstanceUID")

    assert targets.loc[["2.1", "2.2", "2.3"], list(WEIGHT_COLUMNS)].to_numpy().sum() == 0.0
    assert set(targets.loc[["2.1", "2.2", "2.3"], "source"]) == {"none"}


def test_labelled_only_passes_validation(studies):
    validate_targets(labelled_only_targets(studies), studies)


def test_trained_studies_leave_out_studies_whose_weights_are_all_0(studies):
    assert trained_studies(labelled_only_targets(studies)) == {"1.1", "1.2"}


def test_derived_source_names_its_version():
    assert derived_source("v0") == "derived:v0"


def test_trained_studies_leave_out_held_out_studies(studies):
    assert trained_studies(labelled_only_targets(studies), held_out={"1.2"}) == {"1.1"}


def test_soft_derived_targets_are_valid(studies):
    targets = labelled_only_targets(studies)
    targets.loc[targets["source"] == "none", list(FINDINGS)] = 0.7
    targets.loc[targets["source"] == "none", list(WEIGHT_COLUMNS)] = 0.5
    targets.loc[targets["source"] == "none", "source"] = derived_source("v0")

    validate_targets(targets, studies)


# One test per validation rule: each malformed table fails with a message naming the problem.


def test_missing_train_study_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets = targets[targets["StudyInstanceUID"] != "2.2"]

    with pytest.raises(ValueError, match=r"missing 1 train Stud.*2\.2"):
        validate_targets(targets, studies)


def test_unknown_study_is_rejected(studies):
    targets = labelled_only_targets(studies)
    extra = targets.iloc[[0]].assign(StudyInstanceUID="9.9")
    targets = pd.concat([targets, extra], ignore_index=True)

    with pytest.raises(ValueError, match=r"1 unknown Stud.*9\.9"):
        validate_targets(targets, studies)


def test_duplicate_study_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets = pd.concat([targets, targets.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match=r"more than one row.*1\.1"):
        validate_targets(targets, studies)


def test_missing_finding_value_column_is_rejected(studies):
    targets = labelled_only_targets(studies).drop(columns=["Fracture"])

    with pytest.raises(ValueError, match=r"missing columns.*'Fracture'"):
        validate_targets(targets, studies)


def test_missing_finding_weight_column_is_rejected(studies):
    targets = labelled_only_targets(studies).drop(columns=["ACL weight"])

    with pytest.raises(ValueError, match=r"missing columns.*'ACL weight'"):
        validate_targets(targets, studies)


def test_value_above_1_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets.loc[0, "Effusion"] = 1.5

    with pytest.raises(ValueError, match=r"values outside \[0, 1\].*Effusion"):
        validate_targets(targets, studies)


def test_missing_value_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets.loc[0, "Effusion"] = np.nan

    with pytest.raises(ValueError, match=r"values outside \[0, 1\].*Effusion"):
        validate_targets(targets, studies)


def test_negative_weight_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets.loc[0, "MCL weight"] = -0.1

    with pytest.raises(ValueError, match=r"weights outside \[0, 1\].*MCL weight"):
        validate_targets(targets, studies)


def test_unknown_source_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets.loc[0, "source"] = "derived:"

    with pytest.raises(ValueError, match=r"source.*'derived:'"):
        validate_targets(targets, studies)


def test_source_none_with_a_weight_is_rejected(studies):
    targets = labelled_only_targets(studies)
    targets.loc[targets["StudyInstanceUID"] == "2.1", "ACL weight"] = 1.0

    with pytest.raises(ValueError, match=r"source 'none'.*2\.1"):
        validate_targets(targets, studies)


def test_written_version_loads_back_unchanged(tmp_path, studies):
    targets = labelled_only_targets(studies)

    write_targets(targets, tmp_path, LABELLED_ONLY, studies)
    loaded = load_targets(tmp_path, LABELLED_ONLY, studies)

    pd.testing.assert_frame_equal(loaded, targets)


def test_writer_refuses_a_malformed_table(tmp_path, studies):
    targets = labelled_only_targets(studies)
    targets.loc[0, "Effusion"] = 2.0

    with pytest.raises(ValueError, match="Effusion"):
        write_targets(targets, tmp_path, "bad", studies)
    assert not any(tmp_path.rglob("*.parquet"))


def test_rewriting_a_version_with_the_same_table_is_allowed(tmp_path, studies):
    targets = labelled_only_targets(studies)

    first = write_targets(targets, tmp_path, LABELLED_ONLY, studies)
    again = write_targets(targets, tmp_path, LABELLED_ONLY, studies)

    assert again == first


def test_rewriting_a_version_with_equal_values_of_another_dtype_is_allowed(tmp_path, studies):
    targets = labelled_only_targets(studies)
    write_targets(targets, tmp_path, "v0", studies)
    as_ints = targets.astype({column: int for column in WEIGHT_COLUMNS})

    write_targets(as_ints, tmp_path, "v0", studies)


def test_rewriting_a_version_with_a_different_table_is_refused(tmp_path, studies):
    targets = labelled_only_targets(studies)
    write_targets(targets, tmp_path, "v0", studies)
    targets.loc[0, "Effusion"] = 0.5

    with pytest.raises(FileExistsError, match="v0"):
        write_targets(targets, tmp_path, "v0", studies)


def test_loading_validates_the_stored_table(tmp_path, studies):
    write_targets(labelled_only_targets(studies), tmp_path, "v0", studies)
    grown = study_table({"1.1": 1.0, "1.2": 0.0}, ["2.1", "2.2", "2.3", "2.4"])

    with pytest.raises(ValueError, match=r"2\.4"):
        load_targets(tmp_path, "v0", grown)


def test_loading_an_absent_version_names_it(tmp_path, studies):
    with pytest.raises(FileNotFoundError, match="derived-v7"):
        load_targets(tmp_path, "derived-v7", studies)


def test_version_name_must_be_a_plain_file_name(tmp_path, studies):
    with pytest.raises(ValueError, match="version name"):
        write_targets(labelled_only_targets(studies), tmp_path, "../escape", studies)


def test_differences_count_the_studies_whose_column_differs(studies):
    first = labelled_only_targets(studies)
    second = first.copy()
    second.loc[second["StudyInstanceUID"].isin(["2.1", "2.2"]), "Synovitis weight"] = 1.0
    second.loc[second["StudyInstanceUID"] == "2.3", "ACL"] = 1.0

    assert differences(first, second).to_dict() == {"ACL": 1, "Synovitis weight": 2}


def test_identical_targets_have_no_differences(studies):
    targets = labelled_only_targets(studies)

    assert differences(targets, targets.copy()).empty


def test_differences_match_studies_by_uid_not_by_row(studies):
    targets = labelled_only_targets(studies)

    assert differences(targets, targets.iloc[::-1]).empty


def test_differences_of_tables_with_other_studies_are_refused(studies):
    targets = labelled_only_targets(studies)

    with pytest.raises(ValueError, match=r"2\.3"):
        differences(targets, targets[targets["StudyInstanceUID"] != "2.3"])
