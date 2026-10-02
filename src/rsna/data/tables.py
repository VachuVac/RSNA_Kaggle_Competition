"""Study and Series tables: the competition CSVs read from the local `tables` copy.

Owns how `train.csv` (Study table: Report and the twelve Findings) and `train_series.csv` /
`test_series.csv` (Series table, both splits joined with a `split` column), `test.csv` (the test
Studies a Submission needs a row for) and the header of `sample_submission.csv` are read, with
identifiers as strings. Every other module takes the returned
DataFrames; nothing else reads those CSVs. CV folds live here too: `assign_folds` rebuilds them
from the Study table, the Series header table and a seed, so they are never stored as data.
"""

from pathlib import Path

import numpy as np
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
N_FOLDS = 5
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


def assign_folds(study_table: pd.DataFrame, headers: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Deterministic `N_FOLDS`-fold assignment of the train Studies, grouped by patient.

    `study_table` is what `load_study_table` returns; only its Study UIDs and which Studies are
    Labelled are read, never a Training Target, so OOF scores stay comparable across label
    versions. `headers` is the Series header table (`rsna.preprocess.series_headers`), of which
    `StudyInstanceUID` and `PatientID` are read; rows of other Studies are ignored. All Studies of
    one patient share a fold, which is plain Study grouping when every patient has one Study.
    Labelled Studies are spread first so their count per fold differs by at most one (as far as
    patient groups allow), then the rest so fold sizes are as even as the groups allow. The same
    Studies, patients and `seed` give the same folds whatever the row order.

    Returns:
        One row per Study of `study_table`, in its order: `StudyInstanceUID`, `fold` (0-based int).

    Raises:
        ValueError: `headers` covers none of the Studies (a missing header table would otherwise
            silently mean Study grouping), or some Study has no `PatientID` or more than one.
    """
    studies = study_table["StudyInstanceUID"]
    header_rows = headers.loc[headers["StudyInstanceUID"].isin(studies), ["StudyInstanceUID", "PatientID"]]
    if header_rows.empty:
        raise ValueError(
            "the Series header table holds none of the train Studies; read it before assigning folds"
        )
    patient_ids = header_rows.dropna().drop_duplicates().groupby("StudyInstanceUID")["PatientID"].agg(list)
    missing = sorted(set(studies) - set(patient_ids.index))
    if missing:
        raise ValueError(f"no PatientID in the header table for {len(missing)} Studies: {missing[:5]}")
    ambiguous = sorted(patient_ids.index[patient_ids.str.len() > 1])
    if ambiguous:
        raise ValueError(f"{len(ambiguous)} Studies carry more than one PatientID: {ambiguous[:5]}")

    patient = patient_ids.str[0]
    labelled = labelled_studies(study_table)
    groups = pd.DataFrame({"patient": patient, "labelled": patient.index.isin(list(labelled))})
    groups = groups.groupby("patient").agg(size=("labelled", "size"), labelled=("labelled", "sum"))
    # Sorting before the permutation makes the result independent of input row order.
    groups = groups.sort_index().iloc[np.random.default_rng(seed).permutation(len(groups))]
    groups = groups.sort_values(["labelled", "size"], ascending=False, kind="stable")

    labelled_per_fold = [0] * N_FOLDS
    size_per_fold = [0] * N_FOLDS
    fold_of_patient = {}
    for patient_id, size, n_labelled in groups[["size", "labelled"]].itertuples():
        if n_labelled:
            fold = min(range(N_FOLDS), key=lambda k: (labelled_per_fold[k], size_per_fold[k], k))
        else:
            fold = min(range(N_FOLDS), key=lambda k: (size_per_fold[k], k))
        labelled_per_fold[fold] += n_labelled
        size_per_fold[fold] += size
        fold_of_patient[patient_id] = fold
    return pd.DataFrame(
        {"StudyInstanceUID": studies.to_numpy(), "fold": studies.map(patient).map(fold_of_patient).to_numpy()}
    )
