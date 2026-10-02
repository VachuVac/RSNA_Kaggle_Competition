import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.tables import FINDINGS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_targets.py"


def run(yaml: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_script_writes_the_labelled_only_version(tmp_path, synthetic_paths_yaml):
    tables = tmp_path / "cache" / "tables"
    tables.mkdir(parents=True)
    study = pd.DataFrame({"StudyInstanceUID": ["1", "2", "3"], "Report": ["r"] * 3})
    for finding in FINDINGS:
        study[finding] = [1.0, np.nan, np.nan]
    study.to_csv(tables / "train.csv", index=False)

    result = run(synthetic_paths_yaml)

    assert result.returncode == 0, result.stderr
    assert "3 Studies, 1 with weight > 0" in result.stdout
    assert (tmp_path / "cache" / "targets" / "labelled-only.parquet").is_file()


def test_script_exits_2_without_train_csv(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml)

    assert result.returncode == 2
    assert "train.csv" in result.stderr
