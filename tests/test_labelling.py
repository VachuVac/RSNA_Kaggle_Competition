import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rsna.data.tables import FINDINGS
from rsna.preprocess.labelling import (
    AnswerError,
    answer_schema,
    build_conversation,
    load_definitions,
    parse_answer,
    read_statuses,
    run_labelling,
    status_counts,
    status_dir,
    weights_problems,
)
from rsna.preprocess.llm import Answer, final_json
from rsna.preprocess.report_status import Decoding, LabellerConfig, validate_statuses

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT / "configs" / "labels" / "definitions" / "v0.yaml"

# Invented Reports, written for these tests (spec story 2).
REPORTS = {
    "2.1": "Knee MRI. Complete rupture of the ACL. Moderate effusion. Other structures unremarkable.",
    "2.2": "Rodilla: rotura del menisco interno. Sin derrame.",
    "2.3": "Kniegelenk: Innenbandzerrung, kein Erguss.",
}


def answer_json(statuses: dict[str, str], default: str = "not mentioned") -> str:
    entries = {}
    for finding in FINDINGS:
        status = statuses.get(finding, default)
        entries[finding] = {"status": status, "evidence": "" if status == "not mentioned" else "phrase"}
    return json.dumps(entries)


VALID = {
    "2.1": answer_json({"ACL": "present", "Effusion": "present"}),
    "2.2": answer_json({"Medial Meniscus": "present", "Effusion": "absent"}),
    "2.3": answer_json({"MCL": "uncertain", "Effusion": "absent"}),
}
CUT_OFF = '{"ACL": {"status": "pres'


class FakeEngine:
    """Answers each Report with its scripted texts in turn, repeating the last one."""

    def __init__(
        self, scripts: dict[str, list[str]], crash_on_call: int | None = None, too_long: str | None = None
    ) -> None:
        self.scripts = {REPORTS[study]: list(texts) for study, texts in scripts.items()}
        self.crash_on_call = crash_on_call
        self.too_long = REPORTS.get(too_long)
        self.calls = 0
        self.first_attempts: list[str] = []

    def answer(self, conversations, schema, max_tokens):
        self.calls += 1
        if self.calls == self.crash_on_call:
            raise RuntimeError("engine died")
        if self.too_long and any(self.too_long in m["content"] for c in conversations for m in c):
            raise ValueError("prompt longer than the maximum model length")
        answers = []
        for conversation in conversations:
            report = next(r for r in self.scripts if any(r in m["content"] for m in conversation))
            if conversation[-1]["role"] == "user" and report in conversation[-1]["content"]:
                self.first_attempts.append(report)
            texts = self.scripts[report]
            text = texts.pop(0) if len(texts) > 1 else texts[0]
            answers.append(Answer(final_json(text), text, prompt_tokens=100, output_tokens=10))
        return answers


def study_table() -> pd.DataFrame:
    rows = [
        {"StudyInstanceUID": s, "Report": r, **dict.fromkeys(FINDINGS, np.nan)} for s, r in REPORTS.items()
    ]
    return pd.DataFrame(rows)


def config(max_attempts: int = 3, temperature: float = 0.0, model: str = "org/model-7b") -> LabellerConfig:
    return LabellerConfig(
        version="derived-v9",
        model=model,
        revision="abc123",
        sha256="0123abcd",
        definitions="v0",
        decoding=Decoding(temperature=temperature, max_tokens=256, max_attempts=max_attempts),
        mapping={"present": (1, 1), "absent": (0, 1), "not mentioned": (0, 1), "uncertain": (0, 0)},
        weight_zero=(),
        statuses="derived-v9",
    )


def run(tmp_path, engine, studies=tuple(REPORTS), **kwargs):
    kwargs.setdefault("config", config())
    return run_labelling(
        study_table(),
        list(studies),
        engine=engine,
        definitions=load_definitions(V0),
        out_dir=status_dir(tmp_path, "derived-v9"),
        batch_size=kwargs.pop("batch_size", 8),
        **kwargs,
    )


def statuses_of(tmp_path) -> pd.DataFrame:
    return read_statuses(status_dir(tmp_path, "derived-v9")).set_index("StudyInstanceUID")


def test_valid_answers_give_the_status_table(tmp_path):
    run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS}))

    table = statuses_of(tmp_path)
    assert sorted(table.index) == ["2.1", "2.2", "2.3"]
    assert table.loc["2.1", "ACL status"] == "present"
    assert table.loc["2.1", "ACL evidence"] == "phrase"
    assert table.loc["2.2", "Effusion status"] == "absent"
    assert table.loc["2.3", "MCL status"] == "uncertain"
    assert table.loc["2.3", "Fracture status"] == "not mentioned"
    assert table.loc["2.3", "Fracture evidence"] == ""
    assert table["model"].tolist() == ["org/model-7b"] * 3
    assert table["attempts"].tolist() == [1, 1, 1]
    assert table["failure"].tolist() == ["", "", ""]


def test_the_status_table_records_the_report_language(tmp_path):
    run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS}))

    assert statuses_of(tmp_path)["language"].to_dict() == {"2.1": "en", "2.2": "es", "2.3": "de"}


def test_the_status_table_passes_validation(tmp_path):
    run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS}))

    validate_statuses(read_statuses(status_dir(tmp_path, "derived-v9")), study_table())


def test_a_malformed_answer_is_retried_until_a_valid_one(tmp_path):
    summary = run(tmp_path, FakeEngine({"2.1": [CUT_OFF, "not json at all", VALID["2.1"]]}), studies=["2.1"])

    table = statuses_of(tmp_path)
    assert table.loc["2.1", "attempts"] == 3
    assert table.loc["2.1", "ACL status"] == "present"
    assert table.loc["2.1", "failure"] == ""
    assert summary.failures == 0


def test_an_always_malformed_answer_becomes_uncertain_on_every_finding(tmp_path):
    summary = run(tmp_path, FakeEngine({"2.1": [CUT_OFF]}), studies=["2.1"], config=config(max_attempts=2))

    row = statuses_of(tmp_path).loc["2.1"]
    assert [row[f"{f} status"] for f in FINDINGS] == ["uncertain"] * 12
    assert row["attempts"] == 2
    assert row["failure"] != ""
    assert summary.failures == 1


def test_a_report_the_engine_refuses_fails_alone(tmp_path):
    engine = FakeEngine({s: [VALID[s]] for s in REPORTS}, too_long="2.2")

    summary = run(tmp_path, engine)

    table = statuses_of(tmp_path)
    assert table.loc["2.2", "ACL status"] == "uncertain"
    assert "refused" in table.loc["2.2", "failure"]
    assert table.loc["2.1", "ACL status"] == "present"
    assert summary.failures == 1


def test_an_interrupted_run_resumes_without_relabelling_finished_studies(tmp_path):
    with pytest.raises(RuntimeError, match="engine died"):
        run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS}, crash_on_call=2), batch_size=1)
    assert sorted(statuses_of(tmp_path).index) == ["2.1"]

    resumed = FakeEngine({s: [VALID[s]] for s in REPORTS})
    summary = run(tmp_path, resumed, batch_size=1)

    assert sorted(resumed.first_attempts) == sorted([REPORTS["2.2"], REPORTS["2.3"]])
    assert sorted(statuses_of(tmp_path).index) == ["2.1", "2.2", "2.3"]
    assert (summary.labelled, summary.skipped) == (2, 1)


def test_a_rerun_of_a_finished_run_labels_nothing(tmp_path):
    run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS}))
    again = FakeEngine({s: [VALID[s]] for s in REPORTS})

    summary = run(tmp_path, again)

    assert again.calls == 0
    assert (summary.labelled, summary.skipped) == (0, 3)


def test_resuming_with_another_model_is_refused(tmp_path):
    run(tmp_path, FakeEngine({"2.1": [VALID["2.1"]]}), studies=["2.1"])

    with pytest.raises(ValueError, match="model"):
        run(tmp_path, FakeEngine({"2.2": [VALID["2.2"]]}), studies=["2.2"], config=config(model="org/other"))


def test_a_temperature_above_zero_is_refused(tmp_path):
    with pytest.raises(ValueError, match="greedy"):
        run(tmp_path, FakeEngine({"2.1": [VALID["2.1"]]}), config=config(temperature=0.7))


def test_the_log_holds_no_report_text_or_evidence(tmp_path, caplog):
    scripts = {"2.1": [VALID["2.1"].replace("phrase", "Complete rupture of the ACL")], "2.2": [CUT_OFF]}
    with caplog.at_level(logging.INFO):
        run(tmp_path, FakeEngine(scripts), studies=["2.1", "2.2"])

    assert "rupture" not in caplog.text
    assert "menisco" not in caplog.text
    assert "1 failure" in caplog.text


def test_status_counts_are_per_finding_and_per_language(tmp_path):
    run(tmp_path, FakeEngine({s: [VALID[s]] for s in REPORTS} | {"2.3": [CUT_OFF]}))

    by_finding, by_language = status_counts(read_statuses(status_dir(tmp_path, "derived-v9")))

    assert by_finding.loc["Effusion"].to_dict() == {
        "present": 1, "absent": 1, "uncertain": 1, "not mentioned": 0
    }  # fmt: skip
    assert by_language.loc["de"].to_dict() == {
        "present": 0, "absent": 0, "uncertain": 12, "not mentioned": 0, "studies": 1, "failures": 1
    }  # fmt: skip
    assert by_language.loc["es", "present"] == 1


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "no JSON"),
        (json.dumps({"ACL": {"status": "present", "evidence": "x"}}), "missing"),
        (answer_json({"ACL": "torn"}), "status"),
        (answer_json({"ACL": "present"}).replace('"phrase"', '"  "'), "evidence"),
    ],
)
def test_a_malformed_answer_is_rejected_with_its_reason(text, reason):
    with pytest.raises(AnswerError, match=reason):
        parse_answer(text)


def test_not_mentioned_keeps_no_evidence():
    text = json.dumps({f: {"status": "not mentioned", "evidence": "stray"} for f in FINDINGS})

    assert parse_answer(text)["ACL"] == ("not mentioned", "")


def test_definitions_v0_define_every_finding_and_their_examples_are_valid_answers():
    definitions = load_definitions(V0)

    assert set(definitions.findings) == set(FINDINGS)
    assert len(definitions.examples) >= 3
    for example in definitions.examples:
        parse_answer(example.answer)


def test_the_prompt_shows_every_definition_then_the_report_last():
    definitions = load_definitions(V0)

    conversation = build_conversation("An invented report.", definitions)

    assert conversation[0]["role"] == "system"
    assert all(definitions.findings[f] in conversation[0]["content"] for f in FINDINGS)
    assert conversation[-1] == {"role": "user", "content": "An invented report."}


def test_weights_must_match_the_config():
    problems = weights_problems({"revision": "abc123", "hash": "ffff"}, config())

    assert problems == ["weights hash ffff != config sha256 0123abcd"]


def test_the_labelling_run_does_not_import_vllm():
    code = (
        "import runpy, sys; import rsna.preprocess.labelling; "
        f"runpy.run_path({str(ROOT / 'scripts' / 'derive_labels.py')!r}, run_name='not_main'); "
        "assert 'vllm' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_definitions_without_examples_are_refused(tmp_path):
    path = tmp_path / "v9.yaml"
    path.write_text("instructions: Read.\nfindings: {}\n", encoding="utf8")

    with pytest.raises(ValueError, match="examples"):
        load_definitions(path)


@pytest.mark.parametrize(
    ("status", "evidence", "valid"),
    [
        ("absent", "No fracture", True),
        ("absent", "", False),
        ("present", "", False),
        ("not mentioned", "", True),
        ("not mentioned", "No fracture", False),
    ],
)
def test_answer_schema_ties_evidence_to_the_status(status, evidence, valid):
    jsonschema = pytest.importorskip("jsonschema")
    answer = {finding: {"status": "not mentioned", "evidence": ""} for finding in FINDINGS}
    answer["Fracture"] = {"status": status, "evidence": evidence}

    assert jsonschema.Draft202012Validator(answer_schema()).is_valid(answer) == valid
