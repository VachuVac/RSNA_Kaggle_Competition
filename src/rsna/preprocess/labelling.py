"""The labelling run: Reports in, one Report Status per Finding out, resumable per Study.

Owns the Finding definitions (`configs/labels/definitions/<version>.yaml`: instructions, one
definition per Finding with its borderline cases, invented few-shot examples), the prompt built
from them, the JSON Schema of an answer and its parsing, and the run loop: batches of Reports go
to an engine, malformed answers are retried with the reason, a Study with no valid answer after
`max_attempts` is `uncertain` on every Finding, and each finished batch is written atomically as
a part of the Report Status table under `<cache>/derived-labels/<version>/`, so an interrupted
run resumes where it stopped. The engine is anything with `LlmEngine.answer`'s signature; the
real one (`rsna.preprocess.llm.open_llm`) is opened by `scripts/derive_labels.py`, and vLLM is
never imported here. The log carries counts, throughput and failure reasons, never Report text or
evidence (spec story 2). Torch-free and training-time only (CLAUDE.md hard rule 8).
"""

import hashlib
import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
import yaml

from rsna.data.tables import FINDINGS
from rsna.preprocess.llm import Answer
from rsna.preprocess.report_status import (
    EVIDENCE_COLUMNS,
    NOT_MENTIONED,
    STATUS_COLUMNS,
    STATUS_TABLE_COLUMNS,
    STATUSES,
    UNCERTAIN,
    LabellerConfig,
    validate_statuses,
)
from rsna.preprocess.reports import DERIVED_LABELS_DIR, detect_language

log = logging.getLogger(__name__)

DEFINITIONS_DIR = "definitions"
PARTS_DIR = "parts"
RUN_RECORD = "run.json"
# Stands in for an answer with no JSON: its raw text (reasoning, a cut-off object) would only
# lengthen the retry's prompt towards the context limit.
_NO_JSON = "(no complete JSON object)"
_RETRY = "That answer is invalid: {reason}. Answer again for the same report, with one JSON object only."


class Engine(Protocol):
    """What the run needs of an LLM: `rsna.preprocess.llm.LlmEngine.answer`."""

    def answer(
        self, conversations: list[list[dict[str, str]]], schema: dict, max_tokens: int
    ) -> list[Answer]:
        """Answers to `conversations`, in order, constrained to JSON Schema `schema`."""
        ...


class AnswerError(ValueError):
    """An answer that is not a complete, valid set of Report Statuses; the message says why."""


@dataclass(frozen=True)
class Example:
    """An invented Report and its answer JSON, shown to the model before the real Report."""

    language: str
    report: str
    answer: str


@dataclass(frozen=True)
class Definitions:
    """One version of the Finding definitions: `instructions`, `findings` (Finding → definition)."""

    version: str
    instructions: str
    findings: dict[str, str]
    examples: tuple[Example, ...]


@dataclass(frozen=True)
class RunSummary:
    """What one `run_labelling` call did.

    Studies labelled now and skipped as already done, failures among those labelled, attempts
    and tokens over all engine calls, wall time in seconds.
    """

    labelled: int
    skipped: int
    failures: int
    attempts: int
    prompt_tokens: int
    output_tokens: int
    seconds: float


def load_definitions(path: Path) -> Definitions:
    """Read Finding definitions `<version>.yaml` (`instructions`, `findings`, `examples`).

    Each example has `language`, `report` and `answer` (Finding → `[status, evidence]`).

    Raises:
        FileNotFoundError: there is no such file.
        ValueError: a key is missing, a Finding has no definition or an unknown one is defined,
            or an example's answer fails `parse_answer` or quotes evidence not in its report.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf8")) or {}
    missing = [key for key in ("instructions", "findings", "examples") if key not in raw]
    if missing:
        raise ValueError(f"definitions {path}: missing keys {missing}")
    findings = {str(k): " ".join(str(v).split()) for k, v in raw["findings"].items()}
    if set(findings) != set(FINDINGS):
        raise ValueError(
            f"definitions {path}: defined {sorted(findings)}, expected every Finding {list(FINDINGS)}"
        )
    examples = []
    for i, example in enumerate(raw["examples"]):
        answer = json.dumps(
            {f: {"status": example["answer"][f][0], "evidence": example["answer"][f][1]} for f in FINDINGS},
            ensure_ascii=False,
        )
        try:
            parsed = parse_answer(answer)
        except (AnswerError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"definitions {path}: example {i} has an invalid answer: {error}") from None
        flat_report = " ".join(example["report"].split())
        unquoted = [f for f, (_, evidence) in parsed.items() if " ".join(evidence.split()) not in flat_report]
        if unquoted:
            raise ValueError(f"definitions {path}: example {i} evidence for {unquoted} is not in its report")
        examples.append(Example(example["language"], example["report"], answer))
    return Definitions(path.stem, raw["instructions"].strip(), findings, tuple(examples))


def definitions_path(labels_dir: Path, definitions: str) -> Path:
    """Finding definitions version `definitions` beside the labeller configs in `labels_dir`."""
    return labels_dir / DEFINITIONS_DIR / f"{definitions}.yaml"


def answer_schema() -> dict:
    """JSON Schema of an answer: one `{status, evidence}` object per Finding, all required.

    Evidence is "" for `not mentioned` and non-empty for every other status, so the constrained
    decoder cannot produce the evidence-less answer `parse_answer` would refuse.
    """
    stated = [s for s in STATUSES if s != NOT_MENTIONED]
    entry = {
        "anyOf": [
            _entry_schema({"const": NOT_MENTIONED}, {"const": ""}),
            _entry_schema({"enum": stated}, {"type": "string", "minLength": 1}),
        ]
    }
    return {
        "type": "object",
        "properties": dict.fromkeys(FINDINGS, entry),
        "required": list(FINDINGS),
        "additionalProperties": False,
    }


def _entry_schema(status: dict, evidence: dict) -> dict:
    return {
        "type": "object",
        "properties": {"status": status, "evidence": evidence},
        "required": ["status", "evidence"],
        "additionalProperties": False,
    }


def build_conversation(report: str, definitions: Definitions) -> list[dict[str, str]]:
    """The chat for one Report: system prompt, the examples as earlier turns, the Report last."""
    findings = "\n".join(f"- {finding}: {definitions.findings[finding]}" for finding in FINDINGS)
    system = f"{definitions.instructions}\n\nThe findings, in this order:\n{findings}"
    conversation = [{"role": "system", "content": system}]
    for example in definitions.examples:
        conversation.append({"role": "user", "content": example.report})
        conversation.append({"role": "assistant", "content": example.answer})
    conversation.append({"role": "user", "content": report})
    return conversation


def prompt_hash(definitions: Definitions) -> str:
    """sha256 over the conversation template and the answer schema; a prompt change changes it."""
    template = {"conversation": build_conversation("{report}", definitions), "schema": answer_schema()}
    return hashlib.sha256(json.dumps(template, sort_keys=True).encode("utf8")).hexdigest()


def parse_answer(answer_json: str) -> dict[str, tuple[str, str]]:
    """Finding → `(status, evidence)` from an answer's final JSON.

    Evidence is stripped, and "" for `not mentioned` whatever the model wrote.

    Raises:
        AnswerError: no JSON, a Finding missing or unknown, a status outside `STATUSES`, or no
            evidence for a status other than `not mentioned`. The reason names Findings and
            statuses only, never answer text, so it may be logged.
    """
    if not answer_json.strip():
        raise AnswerError("no JSON object (cut off, or no final answer)")
    try:
        parsed = json.loads(answer_json)
    except json.JSONDecodeError:
        raise AnswerError("not valid JSON") from None
    if not isinstance(parsed, dict):
        raise AnswerError("not a JSON object")
    missing = [f for f in FINDINGS if f not in parsed]
    unknown = sorted(k for k in parsed if k not in FINDINGS)
    if missing or unknown:
        raise AnswerError(f"missing Findings {missing}, unknown keys {len(unknown)}")
    result = {}
    for finding in FINDINGS:
        entry = parsed[finding]
        status = entry.get("status") if isinstance(entry, dict) else None
        evidence = entry.get("evidence") if isinstance(entry, dict) else None
        if status not in STATUSES:
            raise AnswerError(f"{finding}: status is not one of {list(STATUSES)}")
        if not isinstance(evidence, str):
            raise AnswerError(f"{finding}: evidence is not a string")
        if status == NOT_MENTIONED:
            evidence = ""
        elif not evidence.strip():
            raise AnswerError(f"{finding}: no evidence for status {status!r}")
        result[finding] = (status, evidence.strip())
    return result


def weights_problems(record: dict, config: LabellerConfig) -> list[str]:
    """How a weights record differs from the config's `revision` and `sha256`; `[]` if it matches.

    `record` is what `rsna.preprocess.llm.read_llm_record` returns.
    """
    problems = []
    if record["revision"] != config.revision:
        problems.append(f"weights revision {record['revision']} != config revision {config.revision}")
    if record["hash"] != config.sha256:
        problems.append(f"weights hash {record['hash']} != config sha256 {config.sha256}")
    return problems


def status_dir(cache: Path, version: str) -> Path:
    """`<cache>/derived-labels/<version>`: where version `version`'s Report Status table lives."""
    return cache / DERIVED_LABELS_DIR / version


def read_statuses(directory: Path) -> pd.DataFrame:
    """The Report Status table written so far in `directory` (`status_dir`), all parts together.

    Columns are `STATUS_TABLE_COLUMNS`; no rows when nothing has been written.
    """
    parts = sorted((directory / PARTS_DIR).glob("*.parquet"))
    if not parts:
        return pd.DataFrame(columns=list(STATUS_TABLE_COLUMNS))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)[list(STATUS_TABLE_COLUMNS)]


def run_labelling(
    study_table: pd.DataFrame,
    studies: Sequence[str],
    *,
    config: LabellerConfig,
    engine: Engine,
    definitions: Definitions,
    out_dir: Path,
    batch_size: int = 128,
) -> RunSummary:
    """Label the Reports of `studies` (UIDs in `study_table`) not yet in `out_dir`'s status table.

    Batches of `batch_size` Reports go to `engine` with `config.decoding.max_tokens`; an answer
    that fails `parse_answer` is retried with its reason appended to the conversation, up to
    `config.decoding.max_attempts` attempts, after which the Study is `uncertain` on every Finding
    with the last reason as its `failure`. Each finished batch is written as one atomic part, so
    after an interruption a rerun skips the Studies already written. `out_dir/run.json` records
    the model, weights and prompt; a rerun whose record differs is refused, so one status table
    never mixes two prompts or models. Logs throughput per batch and, at the end, status counts
    per Finding and per language over the whole table, after checking it with
    `validate_statuses`. A Report the engine refuses with `ValueError` (a prompt longer than the
    context) is a failure like a malformed answer, not retried.

    Raises:
        ValueError: `config.decoding.temperature` is not 0 (the run is greedy only), `out_dir`
            holds a run of another model, weights, prompt or decoding, or the table written
            fails `validate_statuses`.
        KeyError: a Study is not in `study_table`.
    """
    if config.decoding.temperature != 0:
        raise ValueError(f"the labelling run is greedy only; temperature is {config.decoding.temperature}")
    _check_run_record(out_dir, config, definitions)
    done = set(read_statuses(out_dir)["StudyInstanceUID"].astype(str))
    todo = [s for s in dict.fromkeys(studies) if s not in done]
    reports = study_table.set_index(study_table["StudyInstanceUID"].astype(str))["Report"]
    log.info("%d Studies to label, %d already labelled", len(todo), len(studies) - len(todo))

    totals = {"failures": 0, "attempts": 0, "prompt_tokens": 0, "output_tokens": 0}
    start = time.perf_counter()
    for first in range(0, len(todo), batch_size):
        batch_start = time.perf_counter()
        batch = todo[first : first + batch_size]
        rows, counts = _label_batch(batch, [reports[s] for s in batch], config, engine, definitions)
        _write_part(out_dir, pd.DataFrame(rows, columns=list(STATUS_TABLE_COLUMNS)))
        for key in totals:
            totals[key] += counts[key]
        seconds = time.perf_counter() - batch_start
        log.info(
            "%d/%d Studies, %.2f Reports/s, %.0f prompt tok/s, %.0f output tok/s, %d failures so far",
            first + len(batch),
            len(todo),
            len(batch) / seconds,
            counts["prompt_tokens"] / seconds,
            counts["output_tokens"] / seconds,
            totals["failures"],
        )
    seconds = time.perf_counter() - start
    summary = RunSummary(labelled=len(todo), skipped=len(studies) - len(todo), seconds=seconds, **totals)
    log.info(
        "labelled %d Studies in %.0f s (%.2f Reports/s), %d failures, %d attempts, %d prompt and "
        "%d output tokens",
        summary.labelled,
        seconds,
        summary.labelled / seconds if seconds else 0.0,
        summary.failures,
        summary.attempts,
        summary.prompt_tokens,
        summary.output_tokens,
    )
    statuses = read_statuses(out_dir)
    validate_statuses(statuses, study_table)
    by_finding, by_language = status_counts(statuses)
    log.info("status counts per Finding over the whole table:\n%s", by_finding.to_string())
    log.info("status counts per language over the whole table:\n%s", by_language.to_string())
    return summary


def status_counts(statuses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts of each status in a Report Status table, per Finding and per Report language.

    The first table has one row per Finding in `FINDINGS` order; the second one row per language,
    summed over the Findings, plus a `studies` and a `failures` column. Columns follow `STATUSES`.
    """
    long = statuses.melt(id_vars=["language"], value_vars=list(STATUS_COLUMNS), value_name="status")
    by_finding = pd.crosstab(long["variable"].str.removesuffix(" status"), long["status"])
    by_finding = by_finding.reindex(index=list(FINDINGS), columns=list(STATUSES), fill_value=0)
    by_language = pd.crosstab(long["language"], long["status"]).reindex(columns=list(STATUSES), fill_value=0)
    by_language["studies"] = statuses["language"].value_counts()
    failed = statuses["failure"].fillna("").astype(str) != ""
    by_language["failures"] = statuses.loc[failed, "language"].value_counts()
    by_finding.index.name, by_finding.columns.name = "Finding", None
    by_language.columns.name = None
    return by_finding, by_language.fillna(0).astype(int)


def _label_batch(
    studies: list[str],
    reports: list[str],
    config: LabellerConfig,
    engine: Engine,
    definitions: Definitions,
) -> tuple[list[dict], dict[str, int]]:
    conversations = {s: build_conversation(r, definitions) for s, r in zip(studies, reports, strict=True)}
    answers: dict[str, dict[str, tuple[str, str]]] = {}
    reasons: dict[str, str] = {}
    attempts = dict.fromkeys(studies, 0)
    counts = {"failures": 0, "attempts": 0, "prompt_tokens": 0, "output_tokens": 0}
    schema = answer_schema()
    pending = list(studies)
    while pending:
        replies = _answer_each(
            engine, [conversations[s] for s in pending], schema, config.decoding.max_tokens
        )
        counts["attempts"] += len(pending)
        retry = []
        for study, reply in zip(pending, replies, strict=True):
            attempts[study] += 1
            if isinstance(reply, str):
                reasons[study] = reply
                continue
            counts["prompt_tokens"] += reply.prompt_tokens
            counts["output_tokens"] += reply.output_tokens
            try:
                answers[study] = parse_answer(reply.json)
            except AnswerError as error:
                reasons[study] = str(error)
                if attempts[study] < config.decoding.max_attempts:
                    # Greedy decoding repeats itself, so a retry is a repair turn, not a resample.
                    conversations[study] = [
                        *conversations[study],
                        {"role": "assistant", "content": reply.json or _NO_JSON},
                        {"role": "user", "content": _RETRY.format(reason=error)},
                    ]
                    retry.append(study)
        pending = retry

    rows = []
    for study, report in zip(studies, reports, strict=True):
        row = {"StudyInstanceUID": study, "language": detect_language(report), "model": config.model}
        row |= {"attempts": attempts[study], "failure": ""}
        if study in answers:
            for finding, status_col, evidence_col in zip(
                FINDINGS, STATUS_COLUMNS, EVIDENCE_COLUMNS, strict=True
            ):
                row[status_col], row[evidence_col] = answers[study][finding]
        else:
            counts["failures"] += 1
            row["failure"] = f"no valid answer in {attempts[study]} attempts: {reasons[study]}"
            row |= dict.fromkeys(STATUS_COLUMNS, UNCERTAIN) | dict.fromkeys(EVIDENCE_COLUMNS, "")
        rows.append(row)
    return rows, counts


def _answer_each(
    engine: Engine, conversations: list[list[dict[str, str]]], schema: dict, max_tokens: int
) -> list[Answer | str]:
    """The engine's answers, or the reason for each conversation it refuses.

    vLLM raises `ValueError` for a prompt longer than the context, failing the whole call; retried
    one by one, only that Report fails, and it does not stop the run or every rerun of it.
    """
    try:
        return list(engine.answer(conversations, schema, max_tokens))
    except ValueError:
        if len(conversations) == 1:
            return ["the engine refused the prompt (ValueError; too long for the context?)"]
    return [_answer_each(engine, [c], schema, max_tokens)[0] for c in conversations]


def _check_run_record(out_dir: Path, config: LabellerConfig, definitions: Definitions) -> None:
    record = {
        "version": config.version,
        "model": config.model,
        "revision": config.revision,
        "sha256": config.sha256,
        "definitions": definitions.version,
        "prompt_hash": prompt_hash(definitions),
        "max_tokens": config.decoding.max_tokens,
        "max_attempts": config.decoding.max_attempts,
    }
    path = out_dir / RUN_RECORD
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf8"))
        changed = sorted(k for k in record.keys() | existing.keys() if record.get(k) != existing.get(k))
        if changed:
            raise ValueError(
                f"{out_dir} holds a run with other {changed}; name a new Derived Label version or "
                "delete that directory"
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def _write_part(out_dir: Path, rows: pd.DataFrame) -> None:
    parts = out_dir / PARTS_DIR
    parts.mkdir(parents=True, exist_ok=True)
    path = parts / f"part-{len(list(parts.glob('*.parquet'))):05d}.parquet"
    tmp = path.with_name(path.name + ".tmp")
    rows.to_parquet(tmp, index=False)
    os.replace(tmp, path)
