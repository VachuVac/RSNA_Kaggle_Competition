import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.cache import write_array, write_exclusions, write_index, write_params
from rsna.data.transform import TransformParams

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "copy_cache_to_ram.py"
VERSION = "s256-mmpad-p005-995"


def paths_yaml(tmp_path, ram_cache):
    path = tmp_path / "paths.yaml"
    ram = "null" if ram_cache is None else f"'{ram_cache.as_posix()}'"
    path.write_text(
        f"""
synthetic:
  repo: '{tmp_path.as_posix()}'
  cache: '{(tmp_path / "cache").as_posix()}'
  tables: '{(tmp_path / "cache" / "tables").as_posix()}'
  checkpoints: '{(tmp_path / "checkpoints").as_posix()}'
  submissions: '{(tmp_path / "submissions").as_posix()}'
  ram_cache: {ram}
""",
        encoding="utf8",
    )
    return path


def make_version(cache):
    directory = cache / VERSION
    write_params(directory, TransformParams(), git_commit="abc123")
    relpath = write_array(directory, "1.1", np.ones((2, 4, 4), np.uint8))
    write_index(directory, pd.DataFrame({"SeriesInstanceUID": ["1.1"], "array": [relpath]}))
    write_exclusions(directory, pd.DataFrame())


def run(yaml: Path, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT), "--profile", "synthetic", "--paths", str(yaml), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, encoding="utf8")


def test_the_script_copies_the_version_and_measures_the_ram_copy(tmp_path):
    make_version(tmp_path / "cache")

    result = run(paths_yaml(tmp_path, tmp_path / "ram"), "--measure-read")

    assert result.returncode == 0, result.stderr
    assert "copied 4 of 4 files" in result.stdout
    assert f"read 1 arrays, 0.00 GB from {(tmp_path / 'ram' / VERSION).as_posix()}" in result.stdout
    assert (tmp_path / "ram" / VERSION / "series" / "1.1.npy").is_file()


def test_the_script_refuses_a_profile_without_a_ram_root(tmp_path):
    make_version(tmp_path / "cache")

    result = run(paths_yaml(tmp_path, None))

    assert result.returncode == 2
    assert "ram_cache" in result.stderr
