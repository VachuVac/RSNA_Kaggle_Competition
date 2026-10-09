"""Report Statuses: what the labeller read in each Report, and how a version maps them to targets.

Owns the Report Status table's schema and validation, the labeller config
(`configs/labels/<version>.yaml`) and the status → Training Target mapping of a Derived Label
version. The labelling run (`scripts/derive_labels.py`) writes a status table; this module turns
it into a table that `rsna.data.targets.write_targets` stores under the config's version name,
which is also the Derived Label version. Labelled Studies keep their annotation in every version.
Torch-free and training-time only: a Report never reaches inference (CLAUDE.md hard rule 8).

A Report Status table has one row per labelled Study: `StudyInstanceUID`, a status column
(`"<Finding> status"`, one of `STATUSES`) and an evidence column (`"<Finding> evidence"`, the
model's short phrase or empty, stored only under `cache/`) per Finding, then `language` (of the
Report), `model` (the labeller's model id), `attempts` (≥ 1) and `failure` (empty, or why no
valid answer came back; such a Study has `uncertain` on every Finding).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from rsna.data.tables import FINDINGS, labelled_prevalence, labelled_studies
from rsna.data.targets import (
    COLUMNS,
    SOURCE_ANNOTATION,
    WEIGHT_COLUMNS,
    derived_source,
    validate_targets,
    validate_version_name,
)

PRESENT, ABSENT, UNCERTAIN, NOT_MENTIONED = "present", "absent", "uncertain", "not mentioned"
STATUSES = (PRESENT, ABSENT, UNCERTAIN, NOT_MENTIONED)
STATUS_COLUMNS = tuple(f"{finding} status" for finding in FINDINGS)
EVIDENCE_COLUMNS = tuple(f"{finding} evidence" for finding in FINDINGS)
STATUS_TABLE_COLUMNS = (
    "StudyInstanceUID",
    *STATUS_COLUMNS,
    *EVIDENCE_COLUMNS,
    "language",
    "model",
    "attempts",
    "failure",
)
MISSING = "???"
_CONFIG_KEYS = {
    "model": {"id": None, "revision": None, "sha256": None},
    "definitions": None,
    "decoding": {"temperature": None, "max_tokens": None, "max_attempts": None},
    "mapping": {status: {"value": None, "weight": None} for status in STATUSES},
    "weight_zero": None,
    "statuses": None,
}
_OPTIONAL_KEYS = {"statuses"}  # dotted keys a config may leave out
_SHOWN = 5  # offending Studies quoted in an error message


@dataclass(frozen=True)
class Decoding:
    """How the labeller generates: `temperature` 0 is greedy; `max_attempts` bounds the retries."""

    temperature: float
    max_tokens: int
    max_attempts: int


@dataclass(frozen=True)
class LabellerConfig:
    """One Derived Label version, as `load_labeller_config` reads it.

    `version` is the config file's stem and names the Training Target version too. `model`,
    `revision` and `sha256` identify the weights; `definitions` versions the Finding definitions
    the prompt is built from. `mapping` gives each status its `(value, weight)`, each 0 or 1;
    `weight_zero` lists the Findings given weight 0 on every Report-only Study. `statuses` names
    the version whose Report Status table is mapped: `version` itself, or an earlier version whose
    statuses this one maps differently with no new labelling run.
    """

    version: str
    model: str
    revision: str
    sha256: str
    definitions: str
    decoding: Decoding
    mapping: dict[str, tuple[float, float]]
    weight_zero: tuple[str, ...]
    statuses: str


def load_labeller_config(path: Path) -> LabellerConfig:
    """Read `configs/labels/<version>.yaml`.

    The file sets `model.id`, `model.revision`, `model.sha256` (of the fetched weights),
    `definitions` (the Finding definitions version), `decoding.temperature` / `max_tokens` /
    `max_attempts`, `mapping.<status>.value` / `.weight` (0 or 1) for each of `STATUSES`, and
    `weight_zero` (a list of Findings, possibly empty), and optionally `statuses` (the version
    whose Report Status table it maps; its own version when absent). A config naming another
    version's statuses repeats that version's `model`, so the table's model check still holds.

    Raises:
        ValueError: a key is missing, unknown, left `???` or of the wrong type, a mapping number is
            not 0 or 1, `weight_zero` names something other than a Finding, or the stem or
            `statuses` is not a Training Target version name; the message names the dotted keys.
    """
    validate_version_name(path.stem)
    raw = yaml.safe_load(path.read_text(encoding="utf8")) or {}
    problems = _key_problems(raw, _CONFIG_KEYS, prefix="")
    if problems:
        raise ValueError(f"labeller config {path}: {'; '.join(problems)}")

    def read(dotted: str, convert: Callable[[Any], Any], valid: Callable[[Any], bool] = bool) -> Any:
        value = raw
        for key in dotted.split("."):
            value = value[key]
        try:
            converted = convert(value)
        except (TypeError, ValueError):
            converted = None
        if converted is None or isinstance(value, bool) or not valid(converted):
            raise ValueError(f"labeller config {path}: {dotted} has the invalid value {value!r}")
        return converted

    def zero_or_one(x: float) -> bool:
        return x in (0.0, 1.0)

    mapping = {
        status: (
            read(f"mapping.{status}.value", float, zero_or_one),
            read(f"mapping.{status}.weight", float, zero_or_one),
        )
        for status in STATUSES
    }
    weight_zero = read("weight_zero", _list_or_empty, lambda _: True)
    unknown = [f for f in weight_zero if f not in FINDINGS]
    if unknown:
        raise ValueError(
            f"labeller config {path}: weight_zero names {unknown}, not Findings {list(FINDINGS)}"
        )

    def version_name(name: str) -> bool:
        try:
            validate_version_name(name)
        except ValueError:
            return False
        return True

    statuses = read("statuses", str, version_name) if "statuses" in raw else path.stem
    return LabellerConfig(
        version=path.stem,
        model=read("model.id", str),
        revision=read("model.revision", str),
        sha256=read("model.sha256", str),
        definitions=read("definitions", str),
        decoding=Decoding(
            temperature=read("decoding.temperature", float, lambda x: x >= 0),
            max_tokens=read("decoding.max_tokens", _whole, lambda x: x >= 1),
            max_attempts=read("decoding.max_attempts", _whole, lambda x: x >= 1),
        ),
        mapping=mapping,
        weight_zero=tuple(weight_zero),
        statuses=statuses,
    )


def validate_statuses(statuses: pd.DataFrame, study_table: pd.DataFrame) -> None:
    """Check a Report Status table against the Study table; return nothing when it is sound.

    Rules: every column of `STATUS_TABLE_COLUMNS` present; one row per Study; every Study a train
    Study; every status one of `STATUSES` (an empty cell fails); `attempts` an integer ≥ 1; a row
    with a `failure` has `uncertain` on every Finding; any other row has evidence for every
    status but `not mentioned`. Rows may cover any subset of the train
    Studies (a dev-split run labels 29).

    Raises:
        ValueError: the first broken rule, naming the columns, values and (up to five) Studies.
    """
    missing_columns = [c for c in STATUS_TABLE_COLUMNS if c not in statuses.columns]
    if missing_columns:
        raise ValueError(f"Report Status table is missing columns {missing_columns}")

    studies = statuses["StudyInstanceUID"].astype(str)
    duplicated = studies[studies.duplicated()].unique()
    if len(duplicated):
        raise ValueError(f"Report Status table has more than one row for Studies {_abbreviate(duplicated)}")
    unknown = sorted(set(studies) - set(study_table["StudyInstanceUID"].astype(str)))
    if unknown:
        raise ValueError(f"Report Status table has {len(unknown)} unknown Studies: {_abbreviate(unknown)}")

    for column in STATUS_COLUMNS:
        bad = ~statuses[column].isin(STATUSES)
        if bad.any():
            values = sorted({repr(v) for v in statuses.loc[bad, column]})
            raise ValueError(
                f"Report Status table has statuses {', '.join(values)} in column {column!r} for Studies "
                f"{_abbreviate(studies[bad])}; expected one of {list(STATUSES)}"
            )

    attempts = pd.to_numeric(statuses["attempts"], errors="coerce")
    bad_attempts = ~(attempts >= 1) | (attempts % 1 != 0)
    if bad_attempts.any():
        raise ValueError(
            f"Report Status table has attempts that are not whole numbers >= 1 for Studies "
            f"{_abbreviate(studies[bad_attempts])}"
        )

    failed = statuses["failure"].fillna("").astype(str) != ""
    not_uncertain = (statuses[list(STATUS_COLUMNS)] != UNCERTAIN).any(axis=1)
    if (failed & not_uncertain).any():
        raise ValueError(
            "Report Status table rows with a failure must be uncertain on every Finding: Studies "
            f"{_abbreviate(studies[failed & not_uncertain])}"
        )

    for status_column, evidence_column in zip(STATUS_COLUMNS, EVIDENCE_COLUMNS, strict=True):
        unsupported = (
            ~failed
            & (statuses[status_column] != NOT_MENTIONED)
            & (statuses[evidence_column].fillna("").astype(str).str.strip() == "")
        )
        if unsupported.any():
            raise ValueError(
                f"Report Status table has no evidence in {evidence_column!r} for a status other than "
                f"'{NOT_MENTIONED}' for Studies {_abbreviate(studies[unsupported])}"
            )


def statuses_to_targets(
    statuses: pd.DataFrame, study_table: pd.DataFrame, config: LabellerConfig
) -> pd.DataFrame:
    """The Training Target table of Derived Label version `config.version`.

    A Labelled Study gets its annotation with weight 1 and source `annotation`, whatever its
    statuses say and whatever `config.weight_zero` lists. A Report-only Study gets each Finding's
    `(value, weight)` from `config.mapping`, weight 0 on the `weight_zero` Findings, and source
    `derived:<version>`. Rows follow the Study table's order; columns are `targets.COLUMNS`. The
    result passes `validate_targets`; store it with `write_targets(targets, cache, config.version,
    study_table)`.

    Raises:
        ValueError: `statuses` fails `validate_statuses`, a row names a model other than
            `config.model`, or a Report-only Study has no row in it.
    """
    validate_statuses(statuses, study_table)
    other_models = sorted(set(statuses["model"].astype(str)) - {config.model})
    if other_models:
        raise ValueError(
            f"Report Status table was read by {other_models}, not by version {config.version!r}'s "
            f"model {config.model!r}"
        )
    uids = study_table["StudyInstanceUID"].astype(str)
    labelled = uids.isin(labelled_studies(study_table))
    by_study = statuses.assign(StudyInstanceUID=statuses["StudyInstanceUID"].astype(str)).set_index(
        "StudyInstanceUID"
    )
    unlabelled = sorted(set(uids[~labelled]) - set(by_study.index))
    if unlabelled:
        raise ValueError(
            f"{len(unlabelled)} Report-only Studies have no Report Status: {_abbreviate(unlabelled)}"
        )

    targets = pd.DataFrame({"StudyInstanceUID": uids, "source": derived_source(config.version)})
    targets.loc[labelled, "source"] = SOURCE_ANNOTATION
    report_only = mapped_statuses(by_study.reindex(uids[~labelled]).reset_index(), config)
    for finding, weight_column in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        targets[finding] = study_table[finding].astype(float)
        targets.loc[~labelled, finding] = report_only[finding].to_numpy()
        targets[weight_column] = 1.0
        if finding in config.weight_zero:
            targets.loc[~labelled, weight_column] = 0.0
        else:
            targets.loc[~labelled, weight_column] = report_only[weight_column].to_numpy()
    targets = targets[list(COLUMNS)].reset_index(drop=True)
    validate_targets(targets, study_table)
    return targets


def mapped_statuses(statuses: pd.DataFrame, config: LabellerConfig) -> pd.DataFrame:
    """Each status row's Derived Labels under `config.mapping`, Labelled Studies included.

    The table `rsna.preprocess.reports.agreement` compares with the annotations: one row per row
    of `statuses` in its order, columns `StudyInstanceUID`, a 0/1 value per Finding and its weight
    (`WEIGHT_COLUMNS`). Unlike `statuses_to_targets`, no annotation is put back and
    `config.weight_zero` is not applied, so the agreement measures what the labeller read for
    every Finding, including those later kept out of training. `statuses` is not validated here.
    """
    values = {status: value for status, (value, _) in config.mapping.items()}
    weights = {status: weight for status, (_, weight) in config.mapping.items()}
    mapped = pd.DataFrame({"StudyInstanceUID": statuses["StudyInstanceUID"].astype(str).to_numpy()})
    for finding, status_column in zip(FINDINGS, STATUS_COLUMNS, strict=True):
        mapped[finding] = statuses[status_column].map(values).to_numpy()
    for weight_column, status_column in zip(WEIGHT_COLUMNS, STATUS_COLUMNS, strict=True):
        mapped[weight_column] = statuses[status_column].map(weights).to_numpy()
    return mapped


def prevalence(targets: pd.DataFrame, study_table: pd.DataFrame) -> pd.DataFrame:
    """Per Finding, the share of positives among Labelled and among Report-only Studies.

    `targets` is a Training Target table (`statuses_to_targets`). One row per Finding in
    `FINDINGS` order. Columns: `labelled` (mean annotation over the Labelled Studies),
    `report-only` (mean Derived Label over the Report-only Studies with weight 1; NaN when none
    has weight 1) and `report-only weighted` (the share of Report-only Studies with weight 1).
    """
    report_only = targets[~targets["StudyInstanceUID"].astype(str).isin(labelled_studies(study_table))]
    annotated = labelled_prevalence(study_table)
    rows = {}
    for finding, weight_column in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        weighted = report_only[weight_column] == 1.0
        rows[finding] = {
            "labelled": annotated[finding],
            "report-only": report_only.loc[weighted, finding].mean(),
            "report-only weighted": weighted.mean(),
        }
    by_finding = pd.DataFrame.from_dict(rows, orient="index")
    by_finding.index.name = "Finding"
    return by_finding


def status_changes(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """Share of the Studies in both Report Status tables whose status differs, per Finding.

    Measures rerun determinism: two runs of one config, compared over the Studies they share.
    The index is `FINDINGS`; the mean over it is the share of changed status cells.

    Raises:
        ValueError: the tables have no Study in common.
    """
    first_rows = first.set_index(first["StudyInstanceUID"].astype(str))
    second_rows = second.set_index(second["StudyInstanceUID"].astype(str))
    common = first_rows.index.intersection(second_rows.index)
    if common.empty:
        raise ValueError("the two Report Status tables have no Study in common")
    columns = list(STATUS_COLUMNS)
    changed = first_rows.loc[common, columns].to_numpy() != second_rows.loc[common, columns].to_numpy()
    return pd.Series(changed.mean(axis=0), index=list(FINDINGS), name="changed")


def _whole(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError(value)
    return value


def _list_or_empty(value: object) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(value)
    return value


def _key_problems(raw: object, expected: dict, prefix: str) -> list[str]:
    if not isinstance(raw, dict):
        return [f"{prefix.rstrip('.') or 'the file'} must be a mapping"]
    problems = [f"unknown key {prefix}{key}" for key in raw if key not in expected]
    for key, nested in expected.items():
        if key not in raw:
            if f"{prefix}{key}" not in _OPTIONAL_KEYS:
                problems.append(f"missing key {prefix}{key}")
        elif nested is not None:
            problems += _key_problems(raw[key], nested, f"{prefix}{key}.")
        elif raw[key] == MISSING:
            problems.append(f"unset key {prefix}{key} ({MISSING})")
    return problems


def _abbreviate(studies: object) -> str:
    studies = list(studies)
    more = f" and {len(studies) - _SHOWN} more" if len(studies) > _SHOWN else ""
    return f"{studies[:_SHOWN]}{more}"
