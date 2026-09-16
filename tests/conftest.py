"""Shared fixtures. Synthetic inputs only: nothing here touches Raw Data, the Cache or Z:."""

from pathlib import Path

import pytest

PATHS_YAML = """
windows:
  raw: 'Z:/share/raw'
  kagglehub_cache: 'Z:/share/.kagglehub'
  repo: 'D:/repo'
  cache: 'D:/repo/cache'
  tables: 'D:/repo/cache/tables'
  checkpoints: 'D:/repo/checkpoints'
  submissions: 'D:/repo/submissions'

container:
  raw: null
  repo: '/workspace'
  cache: '/workspace/cache'
  tables: '/workspace/cache/tables'
  checkpoints: '/workspace/checkpoints'
  submissions: '/workspace/submissions'
"""


@pytest.fixture
def paths_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "paths.yaml"
    path.write_text(PATHS_YAML, encoding="utf8")
    return path


def write_raw_tree(raw: Path, layout: dict[str, dict[str, dict[str, dict[str, int]]]]) -> Path:
    """Write a synthetic Raw Data tree: `{split: {Study: {Series: {SOP: size_bytes}}}}`."""
    split_dirs = {"train": "train_series", "test": "test_series"}
    for split, studies in layout.items():
        for study, series_map in studies.items():
            for series, slices in series_map.items():
                directory = raw / split_dirs[split] / study / series
                directory.mkdir(parents=True, exist_ok=True)
                for sop, size in slices.items():
                    (directory / f"{sop}.dcm").write_bytes(b"\0" * size)
    return raw


@pytest.fixture
def make_raw_tree():
    return write_raw_tree
