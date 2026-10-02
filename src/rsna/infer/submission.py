"""The Submission table: its contract, checked before anything is written.

A Submission has the header of `sample_submission.csv` (read by `rsna.data.tables`), one row
per test Study of `test.csv` and a probability in [0, 1] per Finding, never NaN
(`docs/competition/README.md`). `validate_submission` checks a table against that contract and
`write_submission` writes only a table that passes, so a malformed `submission.csv` never
exists. The `validate-submission` skill applies the same contract to a written file.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
MAX_LISTED = 5


def validate_submission(submission: pd.DataFrame, studies: pd.DataFrame, header: Sequence[str]) -> None:
    """Check `submission` against the contract; returns nothing when it holds.

    `studies` is the test Study table (`StudyInstanceUID`), `header` the columns of
    `sample_submission.csv`, the first of which is `StudyInstanceUID`.

    Raises:
        ValueError: one message listing every problem: a header other than `header`, a
            duplicate, missing or extra Study (up to `MAX_LISTED` named), a value that is not a
            number in [0, 1] (the column and Study of the first named).
    """
    problems = []
    if list(submission.columns) != list(header):
        problems.append(f"header {list(submission.columns)} is not the sample's {list(header)}")
    ids = submission["StudyInstanceUID"] if "StudyInstanceUID" in submission else pd.Series(dtype=str)
    duplicates = sorted(set(ids[ids.duplicated()]))
    if duplicates:
        problems.append(f"duplicate Studies: {_listed(duplicates)}")
    wanted = set(studies["StudyInstanceUID"])
    if missing := sorted(wanted - set(ids)):
        problems.append(f"{len(missing)} test Studies missing: {_listed(missing)}")
    if extra := sorted(set(ids) - wanted):
        problems.append(f"{len(extra)} Studies not in the test table: {_listed(extra)}")
    for column in [c for c in header[1:] if c in submission]:
        values = pd.to_numeric(submission[column], errors="coerce").to_numpy(dtype=float)
        bad = ~((values >= 0.0) & (values <= 1.0))  # NaN fails both comparisons
        if bad.any():
            first = int(np.argmax(bad))
            problems.append(
                f"{column}: {int(bad.sum())} values not in [0, 1], first {submission[column].iloc[first]!r} "
                f"for Study {ids.iloc[first] if len(ids) > first else '?'}"
            )
    if problems:
        raise ValueError("invalid Submission: " + "; ".join(problems))


def write_submission(
    submission: pd.DataFrame, path: Path, studies: pd.DataFrame, header: Sequence[str]
) -> None:
    """Validate `submission` (`validate_submission`) and write it as CSV to `path`.

    Nothing is written when validation fails. Creates the parent directory.

    Raises:
        ValueError: as `validate_submission`.
    """
    validate_submission(submission, studies, header)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    log.info("wrote %s: %d Studies", path, len(submission))


def _listed(ids: list[str]) -> str:
    more = f" and {len(ids) - MAX_LISTED} more" if len(ids) > MAX_LISTED else ""
    return ", ".join(ids[:MAX_LISTED]) + more
