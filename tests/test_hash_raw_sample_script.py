import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.uid import ExplicitVRLittleEndian

from rsna.data.raw import slice_path
from rsna.preprocess.raw_sample import INDEX_COLUMNS, sample_dir, write_index

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "hash_raw_sample.py"


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def make_sample(tmp_path, make_dicom):
    sample = sample_dir(tmp_path / "cache")
    rows = []
    for i, value in enumerate([100, 300]):
        path = slice_path(sample, "train", "1.1", "1.1.1", f"1.1.1.{i}")
        make_dicom(
            path,
            np.full((6, 8), value, dtype=np.uint16),
            ExplicitVRLittleEndian,
            SOPInstanceUID=path.stem,
            ImagePositionPatient=[0, 0, float(i)],
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            PixelSpacing=[1.0, 1.0],
        )
        rows.append([path.relative_to(sample).as_posix(), 1, "train", "1.1", "1.1.1", path.stem, ""])
    write_index(pd.DataFrame(rows, columns=INDEX_COLUMNS), sample)


def test_hashes_written_by_the_script_check_as_identical(tmp_path, synthetic_paths_yaml, make_dicom):
    make_sample(tmp_path, make_dicom)
    hashes = tmp_path / "hashes.tsv"

    written = run(synthetic_paths_yaml, "--out", str(hashes))
    checked = run(synthetic_paths_yaml, "--check", str(hashes))

    assert written.returncode == 0, written.stderr
    assert checked.returncode == 0, checked.stderr
    assert "1 Series identical" in checked.stdout


def test_a_differing_hash_fails_the_check_and_names_the_series(tmp_path, synthetic_paths_yaml, make_dicom):
    make_sample(tmp_path, make_dicom)
    hashes = tmp_path / "hashes.tsv"
    run(synthetic_paths_yaml, "--out", str(hashes))
    lines = hashes.read_text(encoding="utf8").splitlines()
    hashes.write_text("\n".join(lines[:-1] + [lines[-1][:-4] + "beef"]) + "\n", encoding="utf8")

    result = run(synthetic_paths_yaml, "--check", str(hashes))

    assert result.returncode == 1
    assert "1.1.1 differs" in result.stdout


def test_script_without_a_sample_index_exits_2(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml)

    assert result.returncode == 2
