"""Training Targets: what training reads and Derived Labels are written as, in named versions.

Owns the table's schema, its validation, the named versions stored under `<cache>/targets/`
and the Labelled-only version built from `train.csv`. A version is one row per train Study:
`StudyInstanceUID`, `source`, a value column per Finding (named as in `FINDINGS`) and a weight
column per Finding (`"<Finding> weight"`), values and weights in [0, 1]. A weight of 0 means the
Finding is not trained on for that Study. `source` is `annotation`, `derived:<version>`, or
`none` for a Study with no target at all (every weight 0).

A Derived Label version is written with `write_targets`; training loads the version its config
names with `load_targets`. Both validate against the Study table, so a malformed table
fails before epoch 1. Torch-free: the Prep Env may build versions too.
"""

import os
import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from rsna.data.tables import FINDINGS, labelled_studies

TARGETS_DIR = "targets"
TARGETS_SUFFIX = ".parquet"
LABELLED_ONLY = "labelled-only"
WEIGHT_COLUMNS = tuple(f"{finding} weight" for finding in FINDINGS)
COLUMNS = ("StudyInstanceUID", "source", *FINDINGS, *WEIGHT_COLUMNS)
SOURCE_ANNOTATION = "annotation"
SOURCE_NONE = "none"
DERIVED_PREFIX = "derived:"
_SOURCE = re.compile(rf"^({SOURCE_ANNOTATION}|{SOURCE_NONE}|{DERIVED_PREFIX}[A-Za-z0-9][A-Za-z0-9._-]*)$")
_VERSION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHOWN = 5  # offending Studies quoted in an error message


def labelled_only_targets(study_table: pd.DataFrame) -> pd.DataFrame:
    """The Labelled-only version: annotations with weight 1, Report-only Studies weight 0.

    `study_table` is what `rsna.data.tables.load_study_table` returns. A Labelled Study gets
    its twelve annotated 0/1 values, weight 1 and source `annotation`; a Report-only Study gets
    values 0, weight 0 and source `none`. Rows keep the Study table's order; columns are `COLUMNS`.
    """
    labelled = study_table["StudyInstanceUID"].isin(labelled_studies(study_table))
    targets = pd.DataFrame({"StudyInstanceUID": study_table["StudyInstanceUID"].astype(str)})
    targets["source"] = labelled.map({True: SOURCE_ANNOTATION, False: SOURCE_NONE})
    for finding, weight in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        targets[finding] = study_table[finding].where(labelled, 0.0).astype(float)
        targets[weight] = labelled.astype(float)
    return targets[list(COLUMNS)].reset_index(drop=True)


def validate_targets(targets: pd.DataFrame, study_table: pd.DataFrame) -> None:
    """Check a Training Target table against the Study table; return nothing when it is sound.

    Rules: every column of `COLUMNS` present; one row per Study; every train Study present and
    no other; every value and weight in [0, 1] (NaN fails); every `source` is `annotation`,
    `none` or `derived:<version>`; a `none` row has every weight 0.

    Raises:
        ValueError: the first broken rule, naming the columns or (up to five) Studies at fault.
    """
    missing_columns = [c for c in COLUMNS if c not in targets.columns]
    if missing_columns:
        raise ValueError(f"Training Targets are missing columns {missing_columns}")

    studies = targets["StudyInstanceUID"].astype(str)
    duplicated = studies[studies.duplicated()].unique()
    if len(duplicated):
        raise ValueError(f"Training Targets have more than one row for Studies {_abbreviate(duplicated)}")
    train = set(study_table["StudyInstanceUID"].astype(str))
    absent = sorted(train - set(studies))
    if absent:
        raise ValueError(f"Training Targets are missing {len(absent)} train Studies: {_abbreviate(absent)}")
    unknown = sorted(set(studies) - train)
    if unknown:
        raise ValueError(f"Training Targets have {len(unknown)} unknown Studies: {_abbreviate(unknown)}")

    for kind, columns in (("values", FINDINGS), ("weights", WEIGHT_COLUMNS)):
        numbers = targets[list(columns)].apply(pd.to_numeric, errors="coerce")
        bad = ~numbers.ge(0) | ~numbers.le(1)  # NaN fails both comparisons
        if bad.any(axis=None):
            raise ValueError(
                f"Training Targets have {kind} outside [0, 1] (or missing) in columns "
                f"{[c for c in columns if bad[c].any()]} for Studies {_abbreviate(studies[bad.any(axis=1)])}"
            )

    sources = targets["source"].astype(str)
    bad_sources = sorted(set(sources[~sources.str.match(_SOURCE)]))
    if bad_sources:
        raise ValueError(
            f"Training Targets have source values {bad_sources}; expected "
            f"'{SOURCE_ANNOTATION}', '{SOURCE_NONE}' or '{DERIVED_PREFIX}<version>'"
        )
    weighted_none = (sources == SOURCE_NONE) & _weighted(targets)
    if weighted_none.any():
        raise ValueError(
            f"Training Targets with source '{SOURCE_NONE}' carry a weight > 0 for Studies "
            f"{_abbreviate(studies[weighted_none])}"
        )


def derived_source(version: str) -> str:
    """The `source` value of a row whose targets come from Derived Label version `version`."""
    return f"{DERIVED_PREFIX}{version}"


def differences(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """Per column of `COLUMNS`, how many Studies have a different cell in `second` than in `first`.

    Rows are matched by `StudyInstanceUID`, whatever their order. Only columns with a difference
    appear, in `COLUMNS` order; an empty result means the two tables hold the same targets.

    Raises:
        ValueError: the tables do not cover the same Studies; the message names them.
    """
    first_rows = first.set_index(first["StudyInstanceUID"].astype(str))[list(COLUMNS[1:])]
    second_rows = second.set_index(second["StudyInstanceUID"].astype(str))[list(COLUMNS[1:])]
    unshared = sorted(set(first_rows.index) ^ set(second_rows.index))
    if unshared:
        raise ValueError(f"the two Training Target tables differ in their Studies: {_abbreviate(unshared)}")
    second_rows = second_rows.loc[first_rows.index]
    changed = (first_rows != second_rows).sum()
    return changed[changed > 0].rename("Studies")


def trained_studies(targets: pd.DataFrame, held_out: Iterable[str] = ()) -> set[str]:
    """Studies that contribute a gradient: some weight > 0, and not in `held_out`.

    `held_out` holds Studies out of training, e.g. the Labelled Studies kept as an external check.
    """
    return set(targets.loc[_weighted(targets), "StudyInstanceUID"]) - set(held_out)


def targets_path(cache: Path, name: str) -> Path:
    """Where version `name` lives: `<cache>/targets/<name>.parquet`.

    Raises:
        ValueError: `name` is not a plain file name (letters, digits, `.`, `_`, `-`).
    """
    validate_version_name(name)
    return cache / TARGETS_DIR / f"{name}{TARGETS_SUFFIX}"


def validate_version_name(name: str) -> None:
    """Refuse a Training Target version name that is not a plain file name.

    Raises:
        ValueError: `name` has a character other than letters, digits, `.`, `_`, `-`, or starts
            with `.`, `_` or `-`.
    """
    if not _VERSION_NAME.match(name):
        raise ValueError(f"Training Target version name {name!r} must match {_VERSION_NAME.pattern}")


def write_targets(targets: pd.DataFrame, cache: Path, name: str, study_table: pd.DataFrame) -> Path:
    """Validate `targets` and store it as version `name` under `cache`; return the file path.

    The interface Derived Label versions are written through. The file is written under
    a temporary name and renamed. A version is immutable: rewriting it with an equal table is a
    no-op, with a different one is refused, so a config naming a version always means one table.

    Raises:
        ValueError: the table fails `validate_targets`, or `name` is not a plain file name.
        FileExistsError: version `name` exists with different contents.
    """
    path = targets_path(cache, name)
    validate_targets(targets, study_table)
    table = targets[list(COLUMNS)].reset_index(drop=True)
    if path.exists():
        if _equal(pd.read_parquet(path), table):
            return path
        raise FileExistsError(f"Training Target version {name!r} already exists with other contents: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_targets(cache: Path, name: str, study_table: pd.DataFrame) -> pd.DataFrame:
    """Read version `name` from `cache` and validate it against `study_table`.

    Returns one row per train Study with the `COLUMNS` columns.

    Raises:
        FileNotFoundError: version `name` does not exist; the message names it.
        ValueError: the stored table fails `validate_targets`.
    """
    path = targets_path(cache, name)
    if not path.is_file():
        raise FileNotFoundError(f"Training Target version {name!r} not found at {path}")
    targets = pd.read_parquet(path)
    validate_targets(targets, study_table)
    return targets


def _weighted(targets: pd.DataFrame) -> pd.Series:
    return targets[list(WEIGHT_COLUMNS)].gt(0).any(axis=1)


def _equal(stored: pd.DataFrame, table: pd.DataFrame) -> bool:
    # Equal values whatever the dtypes: an int weight column or another string dtype is one table.
    try:
        pd.testing.assert_frame_equal(stored, table, check_dtype=False, check_column_type=False)
    except AssertionError:
        return False
    return True


def _abbreviate(studies: Iterable[str]) -> str:
    studies = list(studies)
    more = f" and {len(studies) - _SHOWN} more" if len(studies) > _SHOWN else ""
    return f"{studies[:_SHOWN]}{more}"
