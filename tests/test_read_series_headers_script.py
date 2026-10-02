import subprocess
import sys
from pathlib import Path

import pandas as pd

from rsna.preprocess.raw_sample import sample_dir

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "read_series_headers.py"
SERIES = {("train", "st1", "se1"): [100, 200], ("train", "st2", "se2"): [100], ("test", "st3", "se3"): [100]}


def run(yaml: Path, profile: str, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", profile, "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def write_series_tables(tables: Path) -> None:
    tables.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train_series.csv"), ("test", "test_series.csv")):
        rows = [(st, se, "Axial") for (sp, st, se) in SERIES if sp == split]
        pd.DataFrame(rows, columns=["StudyInstanceUID", "SeriesInstanceUID", "Anatomical_Plane"]).to_csv(
            tables / name, index=False
        )


def test_script_writes_the_table_beside_the_raw_data_sample_index(
    tmp_path, synthetic_paths_yaml, make_raw_sample
):
    sample = make_raw_sample(sample_dir(tmp_path / "cache"), SERIES)
    write_series_tables(tmp_path / "cache" / "tables")

    result = run(
        synthetic_paths_yaml,
        "synthetic",
        "--raw-root",
        str(sample),
        "--manifest",
        str(sample / "index.parquet"),
    )

    assert result.returncode == 0, result.stderr
    table = pd.read_parquet(sample / "series_headers.parquet")
    assert list(table["SeriesInstanceUID"]) == ["se1", "se2", "se3"]
    assert "Series: 3, read errors: 0" in result.stdout
    assert "| Axial | rows | 3 | 3 | 1.000 | 1.000 | 1.000 |" in result.stdout


def test_script_with_an_unreadable_series_writes_the_table_and_exits_1(
    tmp_path, synthetic_paths_yaml, make_raw_sample
):
    sample = make_raw_sample(sample_dir(tmp_path / "cache"), SERIES)
    write_series_tables(tmp_path / "cache" / "tables")
    (sample / "train_series" / "st2" / "se2" / "se2.0.dcm").unlink()

    result = run(
        synthetic_paths_yaml,
        "synthetic",
        "--raw-root",
        str(sample),
        "--manifest",
        str(sample / "index.parquet"),
    )

    assert result.returncode == 1
    assert len(pd.read_parquet(sample / "series_headers.parquet")) == 3
    assert "Series: 3, read errors: 1" in result.stdout


def test_script_without_a_raw_root_exits_2(paths_yaml):
    assert run(paths_yaml, "container").returncode == 2


def test_script_without_a_manifest_exits_2(tmp_path, synthetic_paths_yaml):
    assert run(synthetic_paths_yaml, "synthetic").returncode == 2
