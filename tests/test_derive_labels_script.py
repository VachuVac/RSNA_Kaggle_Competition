import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from rsna.data.tables import FINDINGS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "derive_labels.py"
CONFIG = """
model:
  id: org/model-7b
  revision: abc123
  sha256: 0123abcd
definitions: v0
decoding: {temperature: 0.0, max_tokens: 256, max_attempts: 3}
mapping:
  present: {value: 1, weight: 1}
  absent: {value: 0, weight: 1}
  not mentioned: {value: 0, weight: 1}
  uncertain: {value: 0, weight: 0}
weight_zero: []
"""


def run(paths_yaml: Path, config: Path) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--config",
        str(config),
        "--profile",
        "synthetic",
        "--paths",
        str(paths_yaml),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def labels_dir(tmp_path: Path, config: str = CONFIG) -> Path:
    labels = tmp_path / "labels"
    (labels / "definitions").mkdir(parents=True)
    (labels / "definitions" / "v0.yaml").write_text(
        (ROOT / "configs" / "labels" / "definitions" / "v0.yaml").read_text(encoding="utf8"), encoding="utf8"
    )
    (labels / "derived-v9.yaml").write_text(config, encoding="utf8")
    return labels / "derived-v9.yaml"


def with_train_csv_and_weights(tmp_path: Path, paths_yaml: Path, record_hash: str) -> Path:
    tables = tmp_path / "cache" / "tables"
    tables.mkdir(parents=True)
    pd.DataFrame([{"StudyInstanceUID": "2.1", "Report": "Invented.", **dict.fromkeys(FINDINGS)}]).to_csv(
        tables / "train.csv", index=False
    )
    (tmp_path / "weights" / "llm").mkdir(parents=True)
    record = {"repo_id": "org/model-7b", "revision": "abc123", "files": {}, "bytes": 0, "hash": record_hash}
    (tmp_path / "weights" / "llm" / "org__model-7b.json").write_text(json.dumps(record))
    with paths_yaml.open("a", encoding="utf8") as f:
        f.write(f"  weights: '{(tmp_path / 'weights').as_posix()}'\n")
    return paths_yaml


def test_a_config_with_unset_keys_exits_2(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml, labels_dir(tmp_path, CONFIG.replace("abc123", "???")))

    assert result.returncode == 2
    assert "model.revision" in result.stderr


def test_weights_that_differ_from_the_config_exit_1(tmp_path, synthetic_paths_yaml):
    paths_yaml = with_train_csv_and_weights(tmp_path, synthetic_paths_yaml, record_hash="ffff")

    result = run(paths_yaml, labels_dir(tmp_path))

    assert result.returncode == 1
    assert "weights hash ffff != config sha256 0123abcd" in result.stderr


def test_a_config_naming_another_versions_statuses_is_not_labelled(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml, labels_dir(tmp_path, CONFIG + "statuses: derived-v0\n"))

    assert result.returncode == 2
    assert "derived-v0" in result.stderr
