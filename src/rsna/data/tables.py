"""Study and Series tables: the competition CSVs read from the local `tables` copy.

Owns how `train.csv` (Study table: Report and the twelve Findings) and `train_series.csv` /
`test_series.csv` (Series table, both splits joined with a `split` column), `test.csv` (the test
Studies a Submission needs a row for) and the header of `sample_submission.csv` are read, with
identifiers as strings. Every other module takes the returned
DataFrames; nothing else reads those CSVs. CV folds will live here too.
"""

from pathlib import Path

import pandas as pd

STUDY_FILE = "train.csv"
TEST_STUDY_FILE = "test.csv"
SAMPLE_SUBMISSION_FILE = "sample_submission.csv"
SERIES_FILES = {"train": "train_series.csv", "test": "test_series.csv"}
ID_COLUMNS = ("StudyInstanceUID", "SeriesInstanceUID")
# The twelve Findings, in the column order of train.csv and sample_submission.csv.
FINDINGS = (
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
    "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture",
)  # fmt: skip
PLANES = ("Sagittal", "Coronal", "Axial")  # the Series Descriptor's Anatomical_Plane values


def load_study_table(tables: Path) -> pd.DataFrame:
    """One row per training Study: `StudyInstanceUID`, `Report`, then the `FINDINGS` columns.

    Reads `train.csv` from `tables`. Identifiers are strings. A Finding column holds 0.0 / 1.0
    for a Labelled Study and NaN for a Report-only Study (pandas reads the empty cells as
    float NaN), so `frame[list(FINDINGS)].notna().all(axis=1)` selects the Labelled Studies.

    Raises:
        FileNotFoundError: `train.csv` is absent from `tables`.
    """
    path = tables / STUDY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{STUDY_FILE} not found in tables directory {tables}")
    return pd.read_csv(path, dtype={"StudyInstanceUID": str}, encoding="utf8")


def labelled_studies(study_table: pd.DataFrame) -> set[str]:
    """UIDs of the Labelled Studies: those with all twelve Findings annotated.

    `study_table` is what `load_study_table` returns.
    """
    labelled = study_table[list(FINDINGS)].notna().all(axis=1)
    return set(study_table.loc[labelled, "StudyInstanceUID"])


def labelled_prevalence(study_table: pd.DataFrame) -> dict[str, float]:
    """Share of positive Labelled Studies per Finding, in `FINDINGS` order.

    `study_table` is what `load_study_table` returns; Report-only Studies are left out.

    Raises:
        ValueError: `study_table` holds no Labelled Study.
    """
    labelled = study_table[study_table["StudyInstanceUID"].isin(labelled_studies(study_table))]
    if labelled.empty:
        raise ValueError("no Labelled Study in the Study table")
    return {finding: float(labelled[finding].mean()) for finding in FINDINGS}


def load_test_study_table(tables: Path) -> pd.DataFrame:
    """One row per test Study, in file order: the `StudyInstanceUID` column of `test.csv`.

    Kaggle swaps `test.csv` for the real test set at scoring; this is the list a Submission
    needs one row for. Identifiers are strings.

    Raises:
        FileNotFoundError: `test.csv` is absent from `tables`.
    """
    path = tables / TEST_STUDY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{TEST_STUDY_FILE} not found in tables directory {tables}")
    return pd.read_csv(path, usecols=["StudyInstanceUID"], dtype={"StudyInstanceUID": str}, encoding="utf8")


def load_submission_header(tables: Path) -> list[str]:
    """Column names of `sample_submission.csv`, in order: the header a Submission must have.

    Raises:
        FileNotFoundError: `sample_submission.csv` is absent from `tables`.
    """
    path = tables / SAMPLE_SUBMISSION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{SAMPLE_SUBMISSION_FILE} not found in tables directory {tables}")
    return list(pd.read_csv(path, nrows=0, encoding="utf8").columns)


def load_series_table(tables: Path) -> pd.DataFrame:
    """One row per Series of both splits, with `split` as the first column.

    Reads `train_series.csv` and `test_series.csv` from `tables` (the local copy named in
    `configs/paths.yaml`). Identifiers are strings so dotted UIDs survive; the Series
    Descriptor columns are kept as pandas reads them.

    Raises:
        FileNotFoundError: either CSV is absent from `tables`; the message names the file.
    """
    frames = []
    for split, name in SERIES_FILES.items():
        path = tables / name
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found in tables directory {tables}")
        frame = pd.read_csv(path, dtype=dict.fromkeys(ID_COLUMNS, str))
        frame.insert(0, "split", split)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
