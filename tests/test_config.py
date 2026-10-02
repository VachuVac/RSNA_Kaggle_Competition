from pathlib import Path

import pytest
import yaml

from rsna.config import DEFAULT_PATHS_YAML, Paths, load_paths


def test_windows_profile_resolves_to_paths(paths_yaml):
    paths = load_paths("windows", paths_yaml)
    assert paths.profile == "windows"
    assert paths.raw == Path("Z:/share/raw")
    assert paths.kagglehub_cache == Path("Z:/share/.kagglehub")
    assert paths.tables == Path("D:/repo/cache/tables")
    assert paths.submissions == Path("D:/repo/submissions")


def test_container_profile_has_no_raw(paths_yaml):
    paths = load_paths("container", paths_yaml)
    assert paths.raw is None
    assert paths.kagglehub_cache is None
    assert paths.cache == Path("/workspace/cache")


def test_ram_cache_is_container_only(paths_yaml):
    assert load_paths("container", paths_yaml).ram_cache == Path("/ram-cache")
    assert load_paths("windows", paths_yaml).ram_cache is None


def test_unknown_profile_raises(paths_yaml):
    with pytest.raises(ValueError, match="laptop"):
        load_paths("laptop", paths_yaml)


def test_empty_yaml_raises(tmp_path):
    path = tmp_path / "paths.yaml"
    path.write_text("", encoding="utf8")
    with pytest.raises(ValueError, match="windows"):
        load_paths("windows", path)


def test_profile_defaults_to_windows(paths_yaml, monkeypatch):
    monkeypatch.delenv("RSNA_ENV", raising=False)
    assert load_paths(config_path=paths_yaml).profile == "windows"


def test_rsna_env_selects_profile(paths_yaml, monkeypatch):
    monkeypatch.setenv("RSNA_ENV", "container")
    assert load_paths(config_path=paths_yaml).profile == "container"


def test_explicit_profile_overrides_rsna_env(paths_yaml, monkeypatch):
    monkeypatch.setenv("RSNA_ENV", "container")
    assert load_paths("windows", paths_yaml).profile == "windows"


def test_missing_required_key_raises(tmp_path):
    path = tmp_path / "paths.yaml"
    path.write_text("windows:\n  repo: 'D:/repo'\n", encoding="utf8")
    with pytest.raises(ValueError, match="cache"):
        load_paths("windows", path)


def test_unknown_key_raises(tmp_path):
    path = tmp_path / "paths.yaml"
    profile = {k: "x" for k in ("repo", "cache", "tables", "checkpoints", "submissions")}
    profile["chekpoints"] = "typo"
    path.write_text(yaml.safe_dump({"windows": profile}), encoding="utf8")
    with pytest.raises(ValueError, match="chekpoints"):
        load_paths("windows", path)


@pytest.mark.parametrize("profile", ["windows", "container", "kaggle", "raw-sample"])
def test_every_repo_profile_resolves(profile):
    paths = load_paths(profile, DEFAULT_PATHS_YAML)
    assert isinstance(paths, Paths)
    assert isinstance(paths.tables, Path)


def test_repo_container_profile_has_no_raw():
    assert load_paths("container", DEFAULT_PATHS_YAML).raw is None


def test_repo_container_profile_has_a_ram_cache_outside_the_bind_mount():
    paths = load_paths("container", DEFAULT_PATHS_YAML)
    assert paths.ram_cache is not None
    assert not paths.ram_cache.is_relative_to(paths.repo)
