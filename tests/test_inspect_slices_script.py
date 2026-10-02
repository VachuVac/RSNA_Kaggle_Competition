import subprocess
import sys
from pathlib import Path

from rsna.preprocess.raw_sample import sample_dir

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "inspect_slices.py"
SERIES = ("train", "st1", "se1")


def run(yaml: Path, profile: str, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", profile, "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_script_prints_target_and_sibling_from_the_manifest(tmp_path, synthetic_paths_yaml, make_raw_sample):
    sample = make_raw_sample(sample_dir(tmp_path / "cache"), {SERIES: [100, 200]})
    manifest = sample / "index.parquet"

    result = run(
        synthetic_paths_yaml, "synthetic", "--raw-root", str(sample), "--manifest", str(manifest),
        "--slice", "st1", "se1", "se1.0",
    )  # fmt: skip

    assert result.returncode == 0, result.stderr
    assert "== target train Study st1 Series se1 SOP se1.0" in result.stdout
    assert "== sibling train Study st1 Series se1 SOP se1.1" in result.stdout
    assert result.stdout.count("verdict: matches") == 2


def test_script_with_a_target_not_in_the_manifest_exits_1(tmp_path, synthetic_paths_yaml, make_raw_sample):
    sample = make_raw_sample(sample_dir(tmp_path / "cache"), {SERIES: [100]})

    result = run(
        synthetic_paths_yaml, "synthetic", "--raw-root", str(sample),
        "--manifest", str(sample / "index.parquet"), "--slice", "st1", "se1", "nope",
    )  # fmt: skip

    assert result.returncode == 1


def test_script_without_a_raw_root_exits_2(paths_yaml):
    result = run(paths_yaml, "container")

    assert result.returncode == 2


def test_script_without_a_manifest_exits_2(tmp_path, synthetic_paths_yaml):
    result = run(synthetic_paths_yaml, "synthetic")

    assert result.returncode == 2
