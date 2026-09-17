import subprocess
import sys
from pathlib import Path

import pandas as pd

from rsna.data.tables import FINDINGS
from rsna.preprocess.manifest import build_manifest, write_manifest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_data.py"
LAYOUT = {"train": {"1": {"a": {"s1": 10, "s2": 20}}}, "test": {"9": {"z": {"s5": 5}}}}


def write_tables(tables: Path) -> None:
    tables.mkdir(parents=True)
    study = pd.DataFrame({"StudyInstanceUID": ["1"], "Report": ["The knee is normal."]})
    for finding in FINDINGS:
        study[finding] = [0.0]
    study.to_csv(tables / "train.csv", index=False)
    descriptor = {"Fluid_Sensitive": [1], "Fat_Suppression": [1], "Anatomical_Plane": ["Sagittal"]}
    pd.DataFrame({"StudyInstanceUID": ["1"], "SeriesInstanceUID": ["a"], **descriptor}).to_csv(
        tables / "train_series.csv", index=False
    )
    pd.DataFrame({"StudyInstanceUID": ["9"], "SeriesInstanceUID": ["z"], **descriptor}).to_csv(
        tables / "test_series.csv", index=False
    )


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_script_writes_markdown_from_tables_and_manifest(tmp_path, synthetic_paths_yaml, make_raw_tree):
    write_tables(tmp_path / "cache" / "tables")
    manifest = build_manifest(make_raw_tree(tmp_path / "raw", LAYOUT))
    write_manifest(manifest, tmp_path / "cache" / "manifest.parquet")
    out = tmp_path / "audit.md"

    result = run(synthetic_paths_yaml, "--out", str(out))

    assert result.returncode == 0, result.stderr
    text = out.read_text(encoding="utf8")
    assert "| Labelled Studies | 1 |" in text
    assert "| en | 1 |" in text
    assert str(out) in result.stdout


def test_script_prints_markdown_without_out(tmp_path, synthetic_paths_yaml, make_raw_tree):
    write_tables(tmp_path / "cache" / "tables")
    manifest = build_manifest(make_raw_tree(tmp_path / "raw", LAYOUT))
    write_manifest(manifest, tmp_path / "cache" / "manifest.parquet")

    result = run(synthetic_paths_yaml)

    assert result.returncode == 0, result.stderr
    assert "| Labelled Studies | 1 |" in result.stdout


def test_script_fails_without_a_manifest(tmp_path, synthetic_paths_yaml):
    write_tables(tmp_path / "cache" / "tables")

    result = run(synthetic_paths_yaml)

    assert result.returncode == 2
    assert "manifest" in result.stderr
