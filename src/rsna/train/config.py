"""Experiment configs: `configs/exp/NNN-slug.yaml` merged over `configs/base.yaml`.

Owns the merge, the required-value check and the dump of the merged config into the run directory
(`.claude/rules/configs.md`). The base defines every key a run reads; an experiment config sets
only what differs, and a key the base lacks is refused, so a typo fails at load rather than being
silently ignored. A base value of `???` is required: the experiment must set it. The merged
config is a plain nested dict.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import yaml

DEFAULT_BASE = Path(__file__).resolve().parents[3] / "configs" / "base.yaml"
MISSING = "???"
CONFIG_FILE = "config.yaml"
_EXPERIMENT_ID = re.compile(r"^\d{3}-[a-z0-9][a-z0-9-]*$")


def load_config(experiment: Path, base: Path = DEFAULT_BASE) -> dict:
    """The experiment config `experiment` merged over `base`.

    Mappings merge key by key at every depth; any other value (lists included) replaces the
    base value whole.

    Raises:
        ValueError: the experiment sets a key `base` does not define, or a `???` value is left
            unset; the message names the dotted keys.
    """
    merged = _merge(_read(base), _read(experiment), prefix="", unknown=(unknown := []))
    if unknown:
        raise ValueError(f"{experiment} sets keys {base} does not define: {unknown}")
    missing = list(_missing(merged, prefix=""))
    if missing:
        raise ValueError(f"{experiment} leaves required values unset ({MISSING} in {base}): {missing}")
    return merged


def load_base(base: Path = DEFAULT_BASE) -> dict:
    """The base config as written, `???` values included (for defaults such as the encoder name)."""
    return _read(base)


def experiment_id(experiment: Path) -> str:
    """The experiment id `NNN-slug` of the config file `experiment` (its stem).

    Raises:
        ValueError: the stem is not `NNN-slug` (three digits, a dash, lowercase words).
    """
    if not _EXPERIMENT_ID.match(experiment.stem):
        raise ValueError(f"experiment config {experiment.name} must be named NNN-slug.yaml")
    return experiment.stem


def dump_config(cfg: dict, run_dir: Path) -> Path:
    """Write the merged `cfg` as `run_dir/config.yaml` (creating `run_dir`); returns the path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CONFIG_FILE
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    return path


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf8")) or {}


def _merge(base: dict, override: dict, prefix: str, unknown: list[str]) -> dict:
    merged = dict(base)
    for key, value in override.items():
        dotted = f"{prefix}{key}"
        if key not in base:
            unknown.append(dotted)
        elif isinstance(base[key], dict) and isinstance(value, dict):
            merged[key] = _merge(base[key], value, f"{dotted}.", unknown)
        else:
            merged[key] = value
    return merged


def _missing(cfg: dict, prefix: str) -> Iterator[str]:
    for key, value in cfg.items():
        if isinstance(value, dict):
            yield from _missing(value, f"{prefix}{key}.")
        elif value == MISSING:
            yield f"{prefix}{key}"
