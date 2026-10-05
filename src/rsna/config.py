"""Filesystem locations for one environment profile.

Owns reading `configs/paths.yaml` and selecting the profile (`windows`, `container`,
`kaggle`, or `raw-sample`, the Kaggle stand-in in the Training Container) that the current process
runs under. Every other module obtains its paths from
`load_paths()`; nothing else hard-codes a location (CLAUDE.md hard rules 1 and 3).
"""

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_PATHS_YAML = Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"
ENV_VAR = "RSNA_ENV"
DEFAULT_PROFILE = "windows"


@dataclass(frozen=True)
class Paths:
    """Locations of one profile.

    `raw` and `kagglehub_cache` are `None` where Z: is unreachable. `ram_cache` is the
    RAM-backed root that Cache versions are copied to for training (`rsna.data.cache`); `None`
    outside the Training Container. `weights` holds pretrained encoder weights fetched once
    (`rsna.models.study_model.fetch_weights`) and, under `llm/`, the labeller's LLM weights
    (`rsna.preprocess.llm.fetch_llm`); `None` where nothing trains.
    """

    profile: str
    repo: Path
    cache: Path
    tables: Path
    checkpoints: Path
    submissions: Path
    raw: Path | None = None
    kagglehub_cache: Path | None = None
    ram_cache: Path | None = None
    weights: Path | None = None


_OPTIONAL = {"raw", "kagglehub_cache", "ram_cache", "weights"}
_REQUIRED = {f.name for f in fields(Paths)} - _OPTIONAL - {"profile"}


def load_paths(profile: str | None = None, config_path: Path = DEFAULT_PATHS_YAML) -> Paths:
    """Read the paths YAML and return the selected profile as `Path` values.

    The profile is `profile` if given, else `$RSNA_ENV`, else `windows`. The variable
    selects the profile only; every other knob stays in config (`.claude/rules/configs.md`).

    Raises:
        ValueError: unknown profile, missing required key, or a key `Paths` does not define.
    """
    name = profile or os.environ.get(ENV_VAR) or DEFAULT_PROFILE
    profiles: dict[str, dict[str, str | None]] = yaml.safe_load(config_path.read_text(encoding="utf8")) or {}
    if name not in profiles:
        raise ValueError(f"Unknown paths profile {name!r} in {config_path}; known: {sorted(profiles)}")
    entries = profiles[name] or {}

    unknown = set(entries) - _REQUIRED - _OPTIONAL
    if unknown:
        raise ValueError(f"Profile {name!r} has keys Paths does not define: {sorted(unknown)}")
    missing = _REQUIRED - {k for k, v in entries.items() if v is not None}
    if missing:
        raise ValueError(f"Profile {name!r} is missing required keys: {sorted(missing)}")

    return Paths(profile=name, **{k: Path(v) for k, v in entries.items() if v is not None})
