from pathlib import Path

import pytest

from rsna.preprocess.download import CACHE_VAR, DownloadError, fetch, resolve_kagglehub_cache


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
