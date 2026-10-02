import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "copy_cache_to_ram.py"


def run(yaml: Path, profile: str, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", profile, "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_the_script_copies_the_version_and_measures_the_ram_copy(
    tmp_path, synthetic_paths_yaml, make_cache_version
):
    make_cache_version(tmp_path / "cache")

    result = run(synthetic_paths_yaml, "synthetic", "--measure-read")

    assert result.returncode == 0, result.stderr
    assert "copied 5 of 5 files" in result.stdout
    assert (
        f"read 2 arrays, 0.00 GB from {(tmp_path / 'ram' / 's256-mmpad-p005-995').as_posix()}"
        in result.stdout
    )


def test_the_script_refuses_a_profile_without_a_ram_root(paths_yaml):
    result = run(paths_yaml, "windows")

    assert result.returncode == 2
    assert "ram_cache" in result.stderr
