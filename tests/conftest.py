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
