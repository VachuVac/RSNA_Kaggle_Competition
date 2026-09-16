import subprocess
import sys
from pathlib import Path

import pandas as pd

from rsna.preprocess.manifest import MANIFEST_FILE, read_manifest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_manifest.py"
LAYOUT = {"train": {"1": {"a": {"s1": 10}, "b": {"s2": 20}}}, "test": {"9": {"z": {"s3": 5}}}}


def write_tables(tables: Path, train: list[tuple[str, str]], test: list[tuple[str, str]]) -> None:
    tables.mkdir(parents=True)
    for name, rows in (("train_series.csv", train), ("test_series.csv", test)):
        frame = pd.DataFrame(rows, columns=["StudyInstanceUID", "SeriesInstanceUID"])
        frame.to_csv(tables / name, index=False)


def write_paths_yaml(tmp_path: Path) -> Path:
    yaml = tmp_path / "paths.yaml"
    yaml.write_text(
        f"""
synthetic:
  raw: '{(tmp_path / "raw").as_posix()}'
  repo: '{tmp_path.as_posix()}'
  cache: '{(tmp_path / "cache").as_posix()}'
  tables: '{(tmp_path / "cache" / "tables").as_posix()}'
  checkpoints: '{(tmp_path / "checkpoints").as_posix()}'
  submissions: '{(tmp_path / "submissions").as_posix()}'
""",
        encoding="utf8",
    )
    return yaml


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    options = ["--profile", "synthetic", "--paths", str(yaml), "--expected-files", "3"]
    cmd = [sys.executable, str(SCRIPT), *options, *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def test_complete_tree_exits_zero_and_writes_the_manifest(tmp_path, make_raw_tree):
    make_raw_tree(tmp_path / "raw", LAYOUT)
    write_tables(tmp_path / "cache" / "tables", [("1", "a"), ("1", "b")], [("9", "z")])
    yaml = write_paths_yaml(tmp_path)

    result = run(yaml)

    assert result.returncode == 0, result.stderr
    assert "files on disk: 3 (expected 3; match)" in result.stdout
    assert "elapsed" in result.stdout
    assert len(read_manifest(tmp_path / "cache" / MANIFEST_FILE)) == 3


def test_missing_series_exits_non_zero(tmp_path, make_raw_tree):
    make_raw_tree(tmp_path / "raw", LAYOUT)
    write_tables(tmp_path / "cache" / "tables", [("1", "a"), ("1", "b"), ("1", "gone")], [("9", "z")])
    yaml = write_paths_yaml(tmp_path)

    result = run(yaml)

    assert result.returncode == 1
    assert "train/1/gone" in result.stdout


def test_existing_manifest_is_reused_unless_rebuild(tmp_path, make_raw_tree):
    make_raw_tree(tmp_path / "raw", LAYOUT)
    write_tables(tmp_path / "cache" / "tables", [("1", "a"), ("1", "b")], [("9", "z")])
    yaml = write_paths_yaml(tmp_path)
    assert run(yaml).returncode == 0
    (tmp_path / "raw" / "train_series" / "1" / "b" / "s9.dcm").write_bytes(b"")

    assert "files on disk: 3 " in run(yaml).stdout
    assert "files on disk: 4 " in run(yaml, "--rebuild").stdout
