from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rsna.data.tables import FINDINGS
from rsna.data.targets import WEIGHT_COLUMNS, validate_targets, write_targets
from rsna.preprocess.report_status import (
    EVIDENCE_COLUMNS,
    STATUS_COLUMNS,
    LabellerConfig,
    load_labeller_config,
    mapped_statuses,
    prevalence,
    status_changes,
    statuses_to_targets,
    validate_statuses,
)

CONFIG_YAML = """
model:
  id: org/model-7b
  revision: abc123
  sha256: 0123abcd
definitions: v0
decoding:
  temperature: 0.0
  max_tokens: 1024
  max_attempts: 3
mapping:
  present: {value: 1, weight: 1}
  absent: {value: 0, weight: 1}
  not mentioned: {value: 0, weight: 1}
  uncertain: {value: 0, weight: 0}
weight_zero: [Synovitis]
"""


def study_table(labelled: dict[str, float], report_only: list[str]) -> pd.DataFrame:
    """A `train.csv`-shaped Study table: each Labelled Study gets `value` for every Finding."""
    rows = [{"StudyInstanceUID": s, "Report": "r", **dict.fromkeys(FINDINGS, v)} for s, v in labelled.items()]
    rows += [{"StudyInstanceUID": s, "Report": "r", **dict.fromkeys(FINDINGS, np.nan)} for s in report_only]
    return pd.DataFrame(rows)


def status_row(study: str, statuses: dict[str, str], default: str = "not mentioned", **extra) -> dict:
    """A Report Status row: `statuses` per Finding, `default` elsewhere, evidence where stated."""
    row = {
        "StudyInstanceUID": study,
        "language": "en",
        "model": "org/model-7b",
        "attempts": 1,
        "failure": None,
    }
    for finding, status_column, evidence_column in zip(
        FINDINGS, STATUS_COLUMNS, EVIDENCE_COLUMNS, strict=True
    ):
        status = statuses.get(finding, default)
        row[status_column] = status
        row[evidence_column] = None if status == "not mentioned" else "invented phrase"
    return row | extra


def write_config(tmp_path, text: str = CONFIG_YAML, name: str = "derived-v9") -> LabellerConfig:
    path = tmp_path / f"{name}.yaml"
    path.write_text(text, encoding="utf8")
    return load_labeller_config(path)


@pytest.fixture
def studies() -> pd.DataFrame:
    return study_table({"1.1": 1.0, "1.2": 0.0}, ["2.1", "2.2", "2.3"])


@pytest.fixture
def statuses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            status_row(
                "2.1", {"ACL": "present", "MCL": "absent", "Effusion": "uncertain", "Synovitis": "present"}
            ),
            status_row("2.2", {"Medial Meniscus": "present", "Fracture": "absent"}, default="absent"),
            status_row("2.3", {}, default="uncertain", attempts=3, failure="no valid JSON after 3 attempts"),
        ]
    )


@pytest.fixture
def config(tmp_path) -> LabellerConfig:
    return write_config(tmp_path)


# Labeller config


def test_labeller_config_is_named_by_its_file_stem(config):
    assert config.version == "derived-v9"


def test_labeller_config_reads_every_field(config):
    assert (config.model, config.revision, config.sha256) == ("org/model-7b", "abc123", "0123abcd")
    assert config.definitions == "v0"
    assert (config.decoding.temperature, config.decoding.max_tokens, config.decoding.max_attempts) == (
        0.0,
        1024,
        3,
    )
    assert config.mapping == {
        "present": (1.0, 1.0),
        "absent": (0.0, 1.0),
        "not mentioned": (0.0, 1.0),
        "uncertain": (0.0, 0.0),
    }
    assert config.weight_zero == ("Synovitis",)


def test_labeller_config_with_an_unset_value_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"model\.revision"):
        write_config(tmp_path, CONFIG_YAML.replace("abc123", "???"))


def test_labeller_config_with_an_unknown_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"decoding\.top_p"):
        write_config(tmp_path, CONFIG_YAML.replace("max_attempts: 3", "max_attempts: 3\n  top_p: 0.9"))


def test_labeller_config_with_a_missing_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"definitions"):
        write_config(tmp_path, CONFIG_YAML.replace("definitions: v0\n", ""))


def test_labeller_config_mapping_must_cover_every_status(tmp_path):
    with pytest.raises(ValueError, match=r"missing key mapping\.uncertain"):
        write_config(tmp_path, CONFIG_YAML.replace("  uncertain: {value: 0, weight: 0}\n", ""))


def test_labeller_config_mapping_other_than_0_or_1_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"mapping\.present\.value has the invalid value 2"):
        write_config(
            tmp_path, CONFIG_YAML.replace("present: {value: 1, weight: 1}", "present: {value: 2, weight: 1}")
        )


def test_labeller_config_with_an_unset_mapping_value_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"unset key mapping\.absent\.weight"):
        write_config(
            tmp_path,
            CONFIG_YAML.replace("absent: {value: 0, weight: 1}", "absent: {value: 0, weight: '???'}"),
        )


def test_labeller_config_with_a_non_numeric_decoding_value_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"decoding\.max_tokens"):
        write_config(tmp_path, CONFIG_YAML.replace("max_tokens: 1024", "max_tokens: many"))


def test_labeller_config_weight_zero_must_be_a_list(tmp_path):
    with pytest.raises(ValueError, match=r"weight_zero has the invalid value 'Synovitis'"):
        write_config(tmp_path, CONFIG_YAML.replace("[Synovitis]", "Synovitis"))


def test_labeller_config_weight_zero_must_name_findings(tmp_path):
    with pytest.raises(ValueError, match=r"Synovtis"):
        write_config(tmp_path, CONFIG_YAML.replace("[Synovitis]", "[Synovtis]"))


def test_labeller_config_name_must_be_a_version_name(tmp_path):
    with pytest.raises(ValueError, match=r"derived v9"):
        write_config(tmp_path, name="derived v9")


def test_labeller_config_reads_its_own_statuses_by_default(config):
    assert config.statuses == "derived-v9"


def test_labeller_config_may_name_another_versions_statuses(tmp_path):
    config = write_config(tmp_path, CONFIG_YAML + "statuses: derived-v0\n", name="derived-v0s")

    assert (config.version, config.statuses) == ("derived-v0s", "derived-v0")


def test_labeller_config_statuses_must_be_a_version_name(tmp_path):
    with pytest.raises(ValueError, match=r"statuses has the invalid value 'derived v0'"):
        write_config(tmp_path, CONFIG_YAML + "statuses: derived v0\n")


def test_committed_labeller_configs_load_once_filled(tmp_path):
    for path in sorted((Path(__file__).resolve().parents[1] / "configs" / "labels").glob("*.yaml")):
        text = path.read_text(encoding="utf8").replace("???", "filled")
        write_config(tmp_path, text, name=path.stem)


# Report Status table


def test_sound_status_table_passes(statuses, studies):
    validate_statuses(statuses, studies)


def test_invalid_status_names_the_study(statuses, studies):
    statuses.loc[statuses["StudyInstanceUID"] == "2.2", "ACL status"] = "maybe"

    with pytest.raises(ValueError, match=r"'maybe'.*ACL status.*2\.2"):
        validate_statuses(statuses, studies)


def test_missing_finding_status_names_the_study(statuses, studies):
    statuses.loc[statuses["StudyInstanceUID"] == "2.1", "Fracture status"] = None

    with pytest.raises(ValueError, match=r"Fracture status.*2\.1"):
        validate_statuses(statuses, studies)


def test_missing_finding_column_is_refused(statuses, studies):
    with pytest.raises(ValueError, match=r"missing columns.*Baker's status"):
        validate_statuses(statuses.drop(columns=["Baker's status"]), studies)


def test_unknown_study_in_status_table_is_refused(statuses, studies):
    statuses.loc[0, "StudyInstanceUID"] = "9.9"

    with pytest.raises(ValueError, match=r"unknown.*9\.9"):
        validate_statuses(statuses, studies)


def test_duplicate_study_in_status_table_is_refused(statuses, studies):
    with pytest.raises(ValueError, match=r"more than one row.*2\.1"):
        validate_statuses(pd.concat([statuses, statuses.iloc[[0]]], ignore_index=True), studies)


def test_failed_study_must_be_uncertain_everywhere(statuses, studies):
    statuses.loc[statuses["StudyInstanceUID"] == "2.3", "ACL status"] = "present"

    with pytest.raises(ValueError, match=r"failure.*2\.3"):
        validate_statuses(statuses, studies)


def test_status_without_evidence_names_the_study(statuses, studies):
    statuses.loc[statuses["StudyInstanceUID"] == "2.1", "ACL evidence"] = ""

    with pytest.raises(ValueError, match=r"no evidence.*ACL evidence.*2\.1"):
        validate_statuses(statuses, studies)


def test_attempts_below_1_name_the_study(statuses, studies):
    statuses.loc[statuses["StudyInstanceUID"] == "2.2", "attempts"] = 0

    with pytest.raises(ValueError, match=r"attempts.*2\.2"):
        validate_statuses(statuses, studies)


# Statuses → Training Targets


def test_mapped_targets_pass_validation(statuses, studies, config):
    validate_targets(statuses_to_targets(statuses, studies, config), studies)


def test_present_absent_and_not_mentioned_map_to_values_with_weight_1(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert targets.loc["2.1", ["ACL", "MCL", "PF OA"]].tolist() == [1.0, 0.0, 0.0]
    assert targets.loc["2.1", ["ACL weight", "MCL weight", "PF OA weight"]].tolist() == [1.0, 1.0, 1.0]
    assert targets.loc["2.2", list(FINDINGS)].tolist() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def test_uncertain_maps_to_weight_0(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert (targets.loc["2.1", "Effusion"], targets.loc["2.1", "Effusion weight"]) == (0.0, 0.0)


def test_failed_study_has_weight_0_everywhere(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert targets.loc["2.3", list(WEIGHT_COLUMNS)].tolist() == [0.0] * 12


def test_weight_zero_finding_has_weight_0_for_every_report_only_study(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert targets.loc[["2.1", "2.2", "2.3"], "Synovitis weight"].tolist() == [0.0, 0.0, 0.0]


def test_weight_zero_finding_keeps_the_annotation_for_labelled_studies(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert targets.loc[["1.1", "1.2"], "Synovitis"].tolist() == [1.0, 0.0]
    assert targets.loc[["1.1", "1.2"], "Synovitis weight"].tolist() == [1.0, 1.0]


def test_labelled_studies_keep_their_annotation_whatever_their_status(statuses, studies, config):
    labelled_statuses = pd.DataFrame(
        [status_row("1.1", {}, default="absent"), status_row("1.2", {}, default="present")]
    )
    with_labelled = pd.concat([statuses, labelled_statuses], ignore_index=True)

    targets = statuses_to_targets(with_labelled, studies, config).set_index("StudyInstanceUID")

    assert targets.loc["1.1", list(FINDINGS)].tolist() == [1.0] * 12
    assert targets.loc["1.2", list(FINDINGS)].tolist() == [0.0] * 12


def test_sources_are_annotation_and_the_derived_version(statuses, studies, config):
    targets = statuses_to_targets(statuses, studies, config).set_index("StudyInstanceUID")

    assert targets["source"].to_dict() == {
        "1.1": "annotation",
        "1.2": "annotation",
        "2.1": "derived:derived-v9",
        "2.2": "derived:derived-v9",
        "2.3": "derived:derived-v9",
    }


def test_report_only_study_without_statuses_is_refused(statuses, studies, config):
    with pytest.raises(ValueError, match=r"no Report Status.*2\.2"):
        statuses_to_targets(statuses[statuses["StudyInstanceUID"] != "2.2"], studies, config)


def test_statuses_read_by_another_model_are_refused(statuses, studies, config):
    statuses.loc[statuses["StudyInstanceUID"] == "2.2", "model"] = "org/other-20b"

    with pytest.raises(ValueError, match=r"org/other-20b.*derived-v9"):
        statuses_to_targets(statuses, studies, config)


def test_invalid_status_is_refused_by_the_mapping(statuses, studies, config):
    statuses.loc[statuses["StudyInstanceUID"] == "2.1", "MCL status"] = "Present"

    with pytest.raises(ValueError, match=r"2\.1"):
        statuses_to_targets(statuses, studies, config)


def test_mapped_targets_write_as_the_config_version(tmp_path, statuses, studies, config):
    path = write_targets(statuses_to_targets(statuses, studies, config), tmp_path, config.version, studies)

    assert path.name == "derived-v9.parquet"


# Mapped statuses (the Derived Labels compared with the annotations)


def test_mapped_statuses_apply_the_mapping_to_labelled_studies_too(studies, config):
    labelled_statuses = pd.DataFrame(
        [status_row("1.1", {"ACL": "present", "MCL": "uncertain"}, default="absent")]
    )

    mapped = mapped_statuses(labelled_statuses, config).set_index("StudyInstanceUID")

    assert mapped.loc["1.1", ["ACL", "MCL", "PF OA"]].tolist() == [1.0, 0.0, 0.0]
    assert mapped.loc["1.1", ["ACL weight", "MCL weight", "PF OA weight"]].tolist() == [1.0, 0.0, 1.0]


def test_mapped_statuses_ignore_weight_zero(statuses, config):
    mapped = mapped_statuses(statuses, config).set_index("StudyInstanceUID")

    assert mapped.loc["2.1", ["Synovitis", "Synovitis weight"]].tolist() == [1.0, 1.0]


def test_mapped_statuses_have_one_row_per_status_row(statuses, config):
    mapped = mapped_statuses(statuses, config)

    assert mapped["StudyInstanceUID"].tolist() == ["2.1", "2.2", "2.3"]
    assert list(mapped.columns) == ["StudyInstanceUID", *FINDINGS, *WEIGHT_COLUMNS]


# Rerun determinism


def test_status_changes_are_the_share_of_changed_cells_per_finding(statuses):
    rerun = statuses.copy()
    rerun.loc[rerun["StudyInstanceUID"] == "2.1", "ACL status"] = "uncertain"
    rerun.loc[rerun["StudyInstanceUID"] == "2.2", "ACL status"] = "present"
    rerun.loc[rerun["StudyInstanceUID"] == "2.2", "MCL status"] = "present"

    changes = status_changes(statuses, rerun)

    assert changes["ACL"] == pytest.approx(2 / 3)
    assert changes["MCL"] == pytest.approx(1 / 3)
    assert changes["Fracture"] == 0.0
    assert list(changes.index) == list(FINDINGS)


def test_status_changes_compare_only_studies_in_both_tables(statuses):
    rerun = statuses[statuses["StudyInstanceUID"] != "2.1"].iloc[::-1].copy()
    rerun.loc[rerun["StudyInstanceUID"] == "2.2", "ACL status"] = "uncertain"

    assert status_changes(statuses, rerun)["ACL"] == pytest.approx(1 / 2)


def test_status_changes_without_common_studies_are_refused(statuses):
    with pytest.raises(ValueError, match="no Study in common"):
        status_changes(statuses.iloc[:1], statuses.iloc[1:])


# Prevalence


def test_prevalence_of_labelled_studies_is_their_annotation(statuses, studies, config):
    found = prevalence(statuses_to_targets(statuses, studies, config), studies)

    assert found["labelled"].tolist() == [0.5] * len(FINDINGS)


def test_report_only_prevalence_counts_only_weight_1(statuses, studies, config):
    found = prevalence(statuses_to_targets(statuses, studies, config), studies)

    assert found.loc["ACL", "report-only"] == 0.5  # present, absent; the failed Study has weight 0
    assert found.loc["Medial Meniscus", "report-only"] == 0.5  # not mentioned, present
    assert found.loc["Effusion", "report-only"] == 0.0  # absent; uncertain has weight 0


def test_report_only_weighted_share_is_reported_per_finding(statuses, studies, config):
    found = prevalence(statuses_to_targets(statuses, studies, config), studies)

    assert found.loc["ACL", "report-only weighted"] == pytest.approx(2 / 3)
    assert found.loc["Effusion", "report-only weighted"] == pytest.approx(1 / 3)


def test_weight_zero_finding_has_no_report_only_prevalence(statuses, studies, config):
    found = prevalence(statuses_to_targets(statuses, studies, config), studies)

    assert found.loc["Synovitis", "report-only weighted"] == 0.0
    assert np.isnan(found.loc["Synovitis", "report-only"])
