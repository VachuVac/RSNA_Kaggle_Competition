import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.uid import ExplicitVRLittleEndian

from rsna.preprocess.raw_sample import sample_dir, write_index

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dump_tags.py"


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_script_writes_tag_table_from_the_sample_index(tmp_path, synthetic_paths_yaml, make_dicom):
    sample = sample_dir(tmp_path / "cache")
    relpath = "train_series/1/a/s1.dcm"
    make_dicom(sample / relpath, np.zeros((2, 3), np.uint16), ExplicitVRLittleEndian)
    write_index(pd.DataFrame({"split": ["train"], "relpath": [relpath]}), sample)
    out = tmp_path / "tags.md"

    result = run(synthetic_paths_yaml, "--out", str(out))

    assert result.returncode == 0, result.stderr
    assert "| (0028,0010) | Rows | US | 1 | 0 | 1 | 1 |" in out.read_text(encoding="utf8")


def test_script_warns_when_a_geometry_tag_is_not_on_every_slice(tmp_path, synthetic_paths_yaml, make_dicom):
    sample = sample_dir(tmp_path / "cache")
    relpath = "train_series/1/a/s1.dcm"
    make_dicom(sample / relpath, np.zeros((2, 3), np.uint16), ExplicitVRLittleEndian)
    write_index(pd.DataFrame({"split": ["train"], "relpath": [relpath]}), sample)

    result = run(synthetic_paths_yaml, "--out", str(tmp_path / "tags.md"))

    assert "ImagePositionPatient" in result.stderr


def test_script_without_a_sample_index_exits_2(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml)

    assert result.returncode == 2
