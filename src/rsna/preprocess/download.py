"""Download the competition from Kaggle into the kagglehub cache on the share.

Owns the `KAGGLEHUB_CACHE` guard (CLAUDE.md hard rule 5: the cache must sit on `Z:`
before any download, because kagglehub's default lands on the nearly full `C:`) and the
two kagglehub calls the download script makes. kagglehub is imported only inside
`fetch()`, after the guard has passed, so a misconfigured process never reaches Kaggle.
"""

import os
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath

CACHE_VAR = "KAGGLEHUB_CACHE"
SHARE_DRIVE = "Z:"
COMPETITION = "rsna-knee-abnormalities-detection"
DRY_RUN_FILE = "sample_submission.csv"


class DownloadError(RuntimeError):
    """kagglehub refused or failed the download; the message says why (auth, rules, 404)."""


def resolve_kagglehub_cache(
    env: Mapping[str, str] = os.environ,
    *,
    drive: str = SHARE_DRIVE,
    parent_exists: Callable[[Path], bool] = Path.is_dir,
) -> Path:
    """Return the cache directory named by `env[KAGGLEHUB_CACHE]` once it passes the guard.

    `env` and `parent_exists` are injected so tests never read the process environment
    or touch the share. Drive letters are parsed with Windows semantics so the suite
    also passes in the (Linux) Training Container.

    Raises:
        EnvironmentError: the variable is unset or empty, does not resolve to `drive`,
            or its parent directory does not exist (the share is unmounted or the path
            has a typo). The message names hard rule 5.
    """
    value = env.get(CACHE_VAR, "")
    if not value:
        raise OSError(
            f"{CACHE_VAR} is not set. CLAUDE.md hard rule 5: it must point at {drive} "
            f"before any download; kagglehub's default is on C:."
        )
    path = Path(value)
    if PureWindowsPath(value).drive.upper() != drive.upper():
        raise OSError(
            f"{CACHE_VAR}={value!r} is on drive {PureWindowsPath(value).drive or '(none)'}, not {drive}. "
            f"CLAUDE.md hard rule 5: the kagglehub cache lives only on the share."
        )
    if not parent_exists(path.parent):
        raise OSError(
            f"{CACHE_VAR}={value!r}: parent directory {path.parent} does not exist. "
            f"Is the share mounted? (CLAUDE.md hard rule 5)"
        )
    return path


def fetch(competition: str = COMPETITION, *, dry_run: bool = False) -> Path:
    """Download the competition (or, with `dry_run`, only `sample_submission.csv`).

    Call `resolve_kagglehub_cache()` first: kagglehub reads `KAGGLEHUB_CACHE` from the
    process environment when imported here. Credentials come from `~/.kaggle/kaggle.json`
    or `KAGGLE_USERNAME`/`KAGGLE_KEY`; this function never reads or logs them.

    Returns:
        The downloaded file (dry run) or the competition directory inside the cache.

    Raises:
        DownloadError: kagglehub could not authenticate, was refused (rules not accepted),
            found nothing, or the transfer was corrupt. Network errors propagate as-is.
    """
    import kagglehub
    from kagglehub import exceptions as kagglehub_exceptions

    target = DRY_RUN_FILE if dry_run else None
    try:
        return Path(kagglehub.competition_download(competition, path=target))
    except (
        kagglehub_exceptions.CredentialError,
        kagglehub_exceptions.UnauthenticatedError,
        kagglehub_exceptions.KaggleApiHTTPError,
        kagglehub_exceptions.BackendError,
        kagglehub_exceptions.NotFoundError,
        kagglehub_exceptions.DataCorruptionError,
    ) as exc:
        raise DownloadError(f"{type(exc).__name__}: {exc}") from exc
