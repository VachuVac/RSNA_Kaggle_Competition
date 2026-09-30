"""The Prep Env definition lists what CLAUDE.md promises; the prefix lives only in create.ps1."""

import re
from pathlib import Path

import yaml

ENV_DIR = Path(__file__).resolve().parents[1] / "env" / "windows-prep"
REQUIRED_PIP = {
    "kagglehub",
    "kaggle",
    "pydicom",
    "opencv-python-headless",
    "pylibjpeg",
    "pylibjpeg-libjpeg",
    "pylibjpeg-openjpeg",
    "numpy",
    "pandas",
    "pyarrow",
    "pillow",
    "pyyaml",
    "pytest",
    "ruff",
    "pre-commit",
}


def normalize(name):
    """PEP 503 name normalization: pip freeze writes pre_commit, the yml says pre-commit."""
    return re.sub(r"[-_.]+", "-", name).lower()


def load_env():
    return yaml.safe_load((ENV_DIR / "environment.yml").read_text(encoding="utf8"))


def pip_names(env):
    pip_blocks = [d["pip"] for d in env["dependencies"] if isinstance(d, dict)]
    assert pip_blocks, "environment.yml has no pip section"
    return {normalize(re.split(r"[<>=!~]", spec)[0].strip()) for spec in pip_blocks[0]}


def test_channels_are_conda_forge_only():
    assert load_env()["channels"] == ["conda-forge", "nodefaults"]


def test_python_is_312():
    conda_specs = [d for d in load_env()["dependencies"] if isinstance(d, str)]
    assert any(s.startswith("python=3.12") for s in conda_specs)


def test_required_pip_packages_listed():
    assert REQUIRED_PIP <= pip_names(load_env())


def test_no_name_or_prefix_baked_into_yml():
    env = load_env()
    assert "name" not in env and "prefix" not in env, "Prefix and name are set only in create.ps1"


def test_lock_file_committed_and_covers_required_packages():
    lock = (ENV_DIR / "requirements.lock.txt").read_text(encoding="utf8").lower()
    pinned = {normalize(line.split("==")[0]) for line in lock.splitlines() if "==" in line}
    assert REQUIRED_PIP <= pinned


def test_lock_has_only_installable_pins():
    lines = (ENV_DIR / "requirements.lock.txt").read_text(encoding="utf8").splitlines()
    unpinned = [ln for ln in lines if ln and not ln.startswith("#") and "==" not in ln]
    assert not unpinned, f"Not installable outside this machine: {unpinned}"


DOCKER_REQUIREMENTS = ENV_DIR.parent / "docker" / "requirements.txt"
# What decides a Cache array: the Prep Env must build it with the Training Container's versions.
TRANSFORM_LIBRARIES = {
    "numpy",
    "opencv-python-headless",
    "pydicom",
    "pylibjpeg",
    "pylibjpeg-libjpeg",
    "pylibjpeg-openjpeg",
}


def pins(specs):
    return {normalize(s.split("==")[0]): s.split("==")[1].strip() for s in specs if "==" in s}


def container_pins():
    lines = DOCKER_REQUIREMENTS.read_text(encoding="utf8").splitlines()
    return pins(ln for ln in lines if not ln.startswith("#"))


def test_transform_libraries_pinned_to_the_training_container_versions():
    pip_blocks = [d["pip"] for d in load_env()["dependencies"] if isinstance(d, dict)]
    yml = pins(pip_blocks[0])
    expected = {name: container_pins()[name] for name in TRANSFORM_LIBRARIES}
    assert {name: yml.get(name) for name in TRANSFORM_LIBRARIES} == expected


def test_lock_has_the_training_container_versions_of_the_transform_libraries():
    lock = pins((ENV_DIR / "requirements.lock.txt").read_text(encoding="utf8").splitlines())
    expected = {name: container_pins()[name] for name in TRANSFORM_LIBRARIES}
    assert {name: lock.get(name) for name in TRANSFORM_LIBRARIES} == expected


def test_container_pins_are_the_ones_the_spec_names():
    assert {n: container_pins()[n] for n in ("numpy", "opencv-python-headless", "pydicom")} == {
        "numpy": "2.0.2",
        "opencv-python-headless": "4.13.0.92",
        "pydicom": "3.0.2",
    }
