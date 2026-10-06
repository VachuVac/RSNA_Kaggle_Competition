import numpy as np
import pandas as pd
import pytest

from rsna.data.tables import FINDINGS
from rsna.data.targets import WEIGHT_COLUMNS
from rsna.preprocess.reports import (
    DEV,
    LOCKED,
    agreement,
    detect_language,
    disagreements,
    markdown_table,
    read_ledger,
    score_locked,
    split_labelled,
)


@pytest.mark.parametrize(
    ("report", "language"),
    [
        ("Findings: There is a mild knee effusion. The menisci are intact.", "en"),
        ("Rotura del cuerno posterior del menisco interno con derrame sin edema.", "es"),
        ("Medial menisküs arka boynuzunda yırtık ile uyumlu sinyal. Ön çapraz bağ normaldir.", "tr"),
        ("Der Innenmeniskus zeigt einen Riss im Hinterhorn, keine Ergussbildung.", "de"),
        ("Prednje ukršteni ligament je uredne debljine i intenziteta signala.", "hr"),
        ("Het mediale meniscus toont een scheur, geen effusie in de knie.", "nl"),
        ("ΜΡ γόνατος: Ρήξη του οπίσθιου κέρατος του έσω μηνίσκου.", "el"),
        ("МР данни за ставен излив. Медиалният менискус е с лезия на задния рог.", "bg"),
        ("Определяется разрыв заднего рога медиального мениска, выпот.", "ru"),
    ],
)
def test_report_language_from_script_and_function_words(report, language):
    assert detect_language(report) == language


def test_report_without_recognisable_words_is_other():
    assert detect_language("12345 mm 3T") == "other"


# Invented one-line Reports, one per language; none is taken from train.csv.
INVENTED_REPORTS = {
    "en": "The knee shows a tear of the meniscus and there is effusion.",
    "es": "Rotura del menisco con derrame de la rodilla.",
    "de": "Der Meniskus zeigt einen Riss und keine Ergussbildung.",
    "nl": "De knie toont een scheur van het meniscus, geen effusie.",
    "tr": "Diz eklemi menisküs yırtığı ile uyumlu, bulgular normaldir.",
}
LANGUAGES = ["en"] * 10 + ["es"] * 6 + ["de"] * 4 + ["nl"] * 3 + ["tr"] * 1  # 24 Labelled Studies


def labelled_set() -> pd.DataFrame:
    """24 Labelled Studies plus 2 Report-only; each Finding positive in 8 Labelled Studies."""
    rows = []
    for i, language in enumerate(LANGUAGES):
        row = {"StudyInstanceUID": f"1.2.{i:02d}", "Report": INVENTED_REPORTS[language]}
        row.update({finding: float((i + 5 * k) % 3 == 0) for k, finding in enumerate(FINDINGS)})
        rows.append(row)
    for i in range(2):
        row = {"StudyInstanceUID": f"9.9.{i}", "Report": INVENTED_REPORTS["en"]}
        row.update(dict.fromkeys(FINDINGS, np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


def test_split_is_deterministic_per_seed_whatever_the_row_order():
    table = labelled_set()
    first = split_labelled(table, seed=0)
    shuffled = split_labelled(table.sample(frac=1, random_state=3), seed=0)
    assert first.set_index("StudyInstanceUID")["split"].to_dict() == (
        shuffled.set_index("StudyInstanceUID")["split"].to_dict()
    )


def test_split_differs_between_seeds():
    table = labelled_set()
    assert not split_labelled(table, seed=0)["split"].equals(split_labelled(table, seed=1)["split"])


def test_split_holds_only_labelled_studies_half_on_each_side():
    split = split_labelled(labelled_set(), seed=0)
    assert sorted(split["StudyInstanceUID"]) == [f"1.2.{i:02d}" for i in range(24)]
    assert split["split"].value_counts().to_dict() == {DEV: 12, LOCKED: 12}


def test_split_meets_the_positive_floor_on_each_side():
    table = labelled_set()
    split = split_labelled(table, seed=0).merge(table, on="StudyInstanceUID")
    positives = split.groupby("split")[list(FINDINGS)].sum()
    assert (positives >= 4).all().all()


def test_split_spreads_each_language_over_both_sides():
    split = split_labelled(labelled_set(), seed=0)
    counts = pd.crosstab(split["language"], split["split"])
    assert counts.loc[["de", "en", "es"]].to_dict("index") == {
        "de": {DEV: 2, LOCKED: 2},
        "en": {DEV: 5, LOCKED: 5},
        "es": {DEV: 3, LOCKED: 3},
    }
    assert sorted(counts.loc["nl"]) == [1, 2]
    assert sorted(counts.loc["tr"]) == [0, 1]


def test_split_refuses_a_finding_too_rare_for_the_floor():
    table = labelled_set()
    table.loc[table["MCL"] == 1.0, "MCL"] = [1.0] * 7 + [0.0]
    with pytest.raises(ValueError, match="MCL"):
        split_labelled(table, seed=0)


def agreement_inputs():
    """Ten Labelled Studies. ACL: TP 3, FN 1, FP 1, TN 4 among the nine with weight 1; the tenth
    has weight 0. Every other Finding agrees exactly on 4 positives and 5 negatives."""
    annotated_acl = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    derived_acl = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1]
    other = [1, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    studies = [f"1.3.{i}" for i in range(10)]
    table = pd.DataFrame({"StudyInstanceUID": studies, "Report": INVENTED_REPORTS["en"]})
    derived = pd.DataFrame({"StudyInstanceUID": studies, "source": "derived:test"})
    for finding, weight in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        table[finding] = [float(v) for v in (annotated_acl if finding == "ACL" else other)]
        derived[finding] = [float(v) for v in (derived_acl if finding == "ACL" else other)]
        derived[weight] = 1.0
    derived.loc[9, "ACL weight"] = 0.0
    return derived, table, studies


def test_agreement_reports_the_share_of_annotated_positives_excluded():
    derived, table, studies = agreement_inputs()
    derived.loc[0, "MCL weight"] = 0.0  # annotated positive for MCL; 4 positives in all
    assert agreement(derived, table, studies).findings.loc["MCL", "excluded positives"] == pytest.approx(0.25)


def test_agreement_counts_and_rates_for_one_finding():
    derived, table, studies = agreement_inputs()
    acl = agreement(derived, table, studies).findings.loc["ACL"]
    assert acl[["tp", "fp", "fn", "tn"]].tolist() == [3, 1, 1, 4]
    assert acl["sensitivity"] == pytest.approx(0.75)
    assert acl["specificity"] == pytest.approx(0.8)
    assert acl["excluded"] == pytest.approx(0.1)


def test_agreement_kappa_matches_the_hand_worked_value():
    derived, table, studies = agreement_inputs()
    # po = 7/9, pe = (4·4 + 5·5)/81 = 41/81, κ = (63 − 41)/(81 − 41) = 0.55
    assert agreement(derived, table, studies).findings.loc["ACL", "kappa"] == pytest.approx(0.55)


def test_macro_kappa_is_the_mean_over_findings():
    derived, table, studies = agreement_inputs()
    assert agreement(derived, table, studies).macro_kappa == pytest.approx((0.55 + 11 * 1.0) / 12)


def test_macro_kappa_skips_a_finding_with_one_class_only():
    derived, table, studies = agreement_inputs()
    table["Fracture"] = 0.0
    derived["Fracture"] = 0.0
    result = agreement(derived, table, studies)
    assert np.isnan(result.findings.loc["Fracture", "kappa"])
    assert result.macro_kappa == pytest.approx((0.55 + 10 * 1.0) / 11)


def test_macro_kappa_over_named_findings_leaves_the_others_out():
    derived, table, studies = agreement_inputs()
    others = [f for f in FINDINGS if f != "ACL"]
    assert agreement(derived, table, studies).macro_kappa_over(others) == pytest.approx(1.0)


def test_agreement_refuses_a_study_that_is_not_labelled():
    derived, table, studies = agreement_inputs()
    table.loc[0, "ACL"] = np.nan
    with pytest.raises(ValueError, match="not Labelled"):
        agreement(derived, table, studies)


def test_agreement_refuses_a_study_missing_from_the_derived_labels():
    derived, table, studies = agreement_inputs()
    with pytest.raises(ValueError, match="no Derived Label"):
        agreement(derived.iloc[1:], table, studies)


def test_agreement_refuses_a_fractional_weight():
    derived, table, studies = agreement_inputs()
    derived.loc[0, "ACL weight"] = 0.5
    with pytest.raises(ValueError, match="weights for ACL"):
        agreement(derived, table, studies)


def test_agreement_refuses_a_repeated_study():
    derived, table, studies = agreement_inputs()
    with pytest.raises(ValueError, match="more than once"):
        agreement(derived, table, [*studies, studies[0]])


def test_disagreements_list_misses_false_alarms_and_excluded_studies():
    derived, table, studies = agreement_inputs()

    found = disagreements(derived, table, studies)

    assert found[["StudyInstanceUID", "Finding", "annotation"]].to_numpy().tolist() == [
        ["1.3.3", "ACL", 1.0],
        ["1.3.8", "ACL", 0.0],
        ["1.3.9", "ACL", 0.0],
    ]
    assert found["derived"].tolist()[:2] == [0.0, 1.0]
    assert np.isnan(found["derived"].iloc[2])


def exact_derived_labels(table: pd.DataFrame) -> pd.DataFrame:
    labelled = table.dropna(subset=list(FINDINGS))
    derived = labelled[["StudyInstanceUID", *FINDINGS]].copy()
    for weight in WEIGHT_COLUMNS:
        derived[weight] = 1.0
    return derived


def test_locked_score_is_appended_to_the_ledger(tmp_path):
    table = labelled_set()
    result = score_locked(
        exact_derived_labels(table), table, "derived-v0", tmp_path, commit="abc1234", date="2026-10-05"
    )
    assert result.macro_kappa == pytest.approx(1.0)
    [entry] = read_ledger(tmp_path)
    assert (entry["version"], entry["commit"], entry["date"], entry["seed"]) == (
        "derived-v0",
        "abc1234",
        "2026-10-05",
        0,
    )
    assert entry["macro_kappa"] == pytest.approx(1.0)
    assert entry["kappa"]["ACL"] == pytest.approx(1.0)
    assert (tmp_path / "derived-labels" / "locked-ledger.jsonl").is_file()


def test_ledger_refuses_a_second_locked_score_for_the_same_version(tmp_path):
    table = labelled_set()
    derived = exact_derived_labels(table)
    score_locked(derived, table, "derived-v0", tmp_path, commit="abc1234", date="2026-10-05")
    with pytest.raises(FileExistsError, match="derived-v0"):
        score_locked(derived, table, "derived-v0", tmp_path, commit="def5678", date="2026-10-06")
    assert len(read_ledger(tmp_path)) == 1


def test_ledger_keeps_every_version_in_order(tmp_path):
    table = labelled_set()
    derived = exact_derived_labels(table)
    score_locked(derived, table, "derived-v0", tmp_path, commit="abc1234", date="2026-10-05")
    score_locked(derived, table, "derived-v1", tmp_path, commit="def5678", date="2026-10-06")
    assert [entry["version"] for entry in read_ledger(tmp_path)] == ["derived-v0", "derived-v1"]


def test_empty_ledger_reads_as_no_entries(tmp_path):
    assert read_ledger(tmp_path) == []


def test_markdown_table_puts_the_index_first_and_rounds_floats():
    frame = pd.DataFrame(
        {"kappa": [0.61234, float("nan")], "tp": [3, 0]}, index=pd.Index(["ACL", "MCL"], name="Finding")
    )

    assert markdown_table(frame) == (
        "| Finding | kappa | tp |\n|---|---|---|\n| ACL | 0.612 | 3 |\n| MCL | nan | 0 |"
    )
