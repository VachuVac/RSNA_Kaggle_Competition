from pathlib import Path

import pytest

from rsna.preprocess.download import (
    CACHE_VAR,
    TABLE_FILES,
    DownloadError,
    fetch,
    finalize,
    resolve_kagglehub_cache,
)


def test_unset_variable_raises():
    with pytest.raises(EnvironmentError, match=CACHE_VAR):
        resolve_kagglehub_cache({})


def test_empty_variable_raises():
    with pytest.raises(EnvironmentError, match=CACHE_VAR):
        resolve_kagglehub_cache({CACHE_VAR: ""})


@pytest.mark.parametrize("value", ["D:/Vachuskuv_pruser/RSNA/.kagglehub", "C:/Users/me/.cache/kagglehub"])
def test_local_drive_raises_naming_the_rule(value):
    with pytest.raises(EnvironmentError, match="rule 5"):
        resolve_kagglehub_cache({CACHE_VAR: value}, parent_exists=lambda _: True)


def test_local_drive_is_rejected_before_parent_is_checked(tmp_path):
    # tmp_path really exists, so only the drive check can be what rejects it.
    with pytest.raises(EnvironmentError, match="Z:"):
        resolve_kagglehub_cache({CACHE_VAR: str(tmp_path / ".kagglehub")})


def test_share_drive_with_missing_parent_raises():
    with pytest.raises(EnvironmentError, match="parent"):
        resolve_kagglehub_cache({CACHE_VAR: "Z:/nowhere/.kagglehub"}, parent_exists=lambda _: False)


def test_share_drive_with_existing_parent_returns_path():
    seen = []
    result = resolve_kagglehub_cache(
        {CACHE_VAR: "Z:/Student/2025_Vachuska/RSNA/data/.kagglehub"},
        parent_exists=lambda p: seen.append(p) is None,
    )
    assert result == Path("Z:/Student/2025_Vachuska/RSNA/data/.kagglehub")
    assert seen == [Path("Z:/Student/2025_Vachuska/RSNA/data")]


def test_lowercase_drive_letter_is_accepted():
    result = resolve_kagglehub_cache({CACHE_VAR: "z:/share/.kagglehub"}, parent_exists=lambda _: True)
    assert result == Path("z:/share/.kagglehub")


kagglehub = pytest.importorskip("kagglehub", reason="Prep Env only; the Training Container has no kagglehub")


def test_fetch_translates_kagglehub_failures_into_download_error(monkeypatch):
    def refuse(handle, path=None):
        raise kagglehub.exceptions.UnauthenticatedError()

    monkeypatch.setattr(kagglehub, "competition_download", refuse)
    with pytest.raises(DownloadError, match="authenticat"):
        fetch("some-competition", dry_run=True)


def fake_download(root):
    return lambda handle, path=None: str(root / (path or handle))


def test_fetch_dry_run_returns_sample_submission_path(monkeypatch, tmp_path):
    monkeypatch.setattr(kagglehub, "competition_download", fake_download(tmp_path))
    assert fetch("some-competition", dry_run=True) == tmp_path / "sample_submission.csv"


def test_fetch_full_returns_competition_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(kagglehub, "competition_download", fake_download(tmp_path))
    assert fetch("some-competition") == tmp_path / "some-competition"


# --- finalize: promote the extracted tree to Raw Data and copy the tables locally ---


def downloaded_competition(cache: Path, slug: str = "some-competition") -> Path:
    """A kagglehub cache after a complete competition download: tree + `.complete` marker."""
    tree = cache / "competitions" / slug
    (tree / "train_images" / "1.2.3").mkdir(parents=True)
    (tree / "train_images" / "1.2.3" / "1.dcm").write_bytes(b"\0" * 8)
    for name in TABLE_FILES:
        (tree / name).write_text(f"{name}\n1\n", encoding="utf8")
    (cache / "competitions" / f"{slug}.complete").touch()
    return tree


@pytest.fixture
def downloaded_cache(tmp_path):
    cache = tmp_path / ".kagglehub"
    downloaded_competition(cache)
    return cache


def test_finalize_renames_the_tree_to_raw_and_copies_the_tables(downloaded_cache, tmp_path):
    raw, tables = tmp_path / "raw", tmp_path / "local" / "tables"

    result = finalize(downloaded_cache, raw, tables, competition="some-competition")

    assert result.renamed is True
    assert (raw / "train_images" / "1.2.3" / "1.dcm").read_bytes() == b"\0" * 8
    assert not (downloaded_cache / "competitions" / "some-competition").exists()
    # A marker without its tree would make kagglehub re-download 570 GB on the next run.
    assert not (downloaded_cache / "competitions" / "some-competition.complete").exists()
    assert sorted(p.name for p in tables.iterdir()) == sorted(TABLE_FILES)
    assert (tables / "train.csv").read_text(encoding="utf8") == "train.csv\n1\n"
    assert (raw / "train.csv").exists()  # copied, not moved: the Raw Data tree stays whole


def test_finalize_refuses_an_incomplete_download(downloaded_cache, tmp_path):
    (downloaded_cache / "competitions" / "some-competition.complete").unlink()

    with pytest.raises(DownloadError, match="complete"):
        finalize(downloaded_cache, tmp_path / "raw", tmp_path / "tables", competition="some-competition")
    assert (downloaded_cache / "competitions" / "some-competition").is_dir()


def test_finalize_refuses_while_the_archive_still_exists(downloaded_cache, tmp_path):
    (downloaded_cache / "competitions" / "some-competition.archive").write_bytes(b"partial")

    with pytest.raises(DownloadError, match="archive"):
        finalize(downloaded_cache, tmp_path / "raw", tmp_path / "tables", competition="some-competition")


def test_finalize_refuses_when_a_table_is_missing_from_the_tree(downloaded_cache, tmp_path):
    tree = downloaded_cache / "competitions" / "some-competition"
    (tree / "test_series.csv").unlink()

    with pytest.raises(DownloadError, match="test_series.csv"):
        finalize(downloaded_cache, tmp_path / "raw", tmp_path / "tables", competition="some-competition")
    assert tree.is_dir()


def test_finalize_is_idempotent_once_raw_exists(downloaded_cache, tmp_path):
    raw, tables = tmp_path / "raw", tmp_path / "tables"
    finalize(downloaded_cache, raw, tables, competition="some-competition")

    result = finalize(downloaded_cache, raw, tables, competition="some-competition")

    assert result.renamed is False
    assert (raw / "train_images" / "1.2.3" / "1.dcm").exists()
    assert sorted(p.name for p in tables.iterdir()) == sorted(TABLE_FILES)


def test_finalize_refuses_when_both_raw_and_the_cache_tree_exist(downloaded_cache, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()

    with pytest.raises(DownloadError, match="both"):
        finalize(downloaded_cache, raw, tmp_path / "tables", competition="some-competition")
