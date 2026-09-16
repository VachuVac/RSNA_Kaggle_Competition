"""Study and Series tables: the competition CSVs read from the local `tables` copy.

Owns how `train.csv`, `train_series.csv` and `test_series.csv` are read (identifiers as
strings, both splits joined with a `split` column). Every other module takes the returned
DataFrames; nothing else reads those CSVs. CV folds will live here too.
"""

from pathlib import Path

import pandas as pd

SERIES_FILES = {"train": "train_series.csv", "test": "test_series.csv"}
ID_COLUMNS = ("StudyInstanceUID", "SeriesInstanceUID")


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
