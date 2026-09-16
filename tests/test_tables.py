from pathlib import Path

import pandas as pd
import pytest

from rsna.data.tables import load_series_table


def write_series_csv(tables: Path, name: str, rows: list[tuple[str, str]]) -> None:
    pd.DataFrame(
        {
            "StudyInstanceUID": [r[0] for r in rows],
            "SeriesInstanceUID": [r[1] for r in rows],
            "Fluid_Sensitive": [1] * len(rows),
            "Fat_Suppression": [0] * len(rows),
            "Anatomical_Plane": ["Sagittal"] * len(rows),
        }
    ).to_csv(tables / name, index=False)


def test_series_table_joins_both_splits_with_a_split_column(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a"), ("1", "b")])
    write_series_csv(tmp_path, "test_series.csv", [("9", "z")])

    table = load_series_table(tmp_path)

    assert list(table.columns[:3]) == ["split", "StudyInstanceUID", "SeriesInstanceUID"]
    assert table[["split", "StudyInstanceUID", "SeriesInstanceUID"]].to_dict("records") == [
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "a"},
        {"split": "train", "StudyInstanceUID": "1", "SeriesInstanceUID": "b"},
        {"split": "test", "StudyInstanceUID": "9", "SeriesInstanceUID": "z"},
    ]


def test_series_table_keeps_the_series_descriptor(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a")])
    write_series_csv(tmp_path, "test_series.csv", [])

    table = load_series_table(tmp_path)

    assert table.loc[0, "Anatomical_Plane"] == "Sagittal"


def test_identifiers_are_read_as_strings(tmp_path):
    # UIDs are dotted digits; pandas would otherwise parse "1.2" as a float.
    write_series_csv(tmp_path, "train_series.csv", [("1.20", "3.40")])
    write_series_csv(tmp_path, "test_series.csv", [])

    table = load_series_table(tmp_path)

    assert table.loc[0, "StudyInstanceUID"] == "1.20"
    assert table.loc[0, "SeriesInstanceUID"] == "3.40"


def test_missing_series_csv_raises(tmp_path):
    write_series_csv(tmp_path, "train_series.csv", [("1", "a")])
    with pytest.raises(FileNotFoundError, match="test_series.csv"):
        load_series_table(tmp_path)
