import subprocess
import sys
from pathlib import Path

from rsna.preprocess.raw_sample import sample_dir

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "hash_raw_sample.py"


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def make_sample(tmp_path, make_raw_sample):
    make_raw_sample(sample_dir(tmp_path / "cache"), {("train", "1.1", "1.1.1"): [100, 300]})


def test_hashes_written_by_the_script_check_as_identical(tmp_path, synthetic_paths_yaml, make_raw_sample):
    make_sample(tmp_path, make_raw_sample)
    hashes = tmp_path / "hashes.tsv"

    written = run(synthetic_paths_yaml, "--out", str(hashes))
    checked = run(synthetic_paths_yaml, "--check", str(hashes))

    assert written.returncode == 0, written.stderr
    assert checked.returncode == 0, checked.stderr
    assert "1 Series identical" in checked.stdout


def test_a_differing_hash_fails_the_check_and_names_the_series(
    tmp_path, synthetic_paths_yaml, make_raw_sample
):
    make_sample(tmp_path, make_raw_sample)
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
