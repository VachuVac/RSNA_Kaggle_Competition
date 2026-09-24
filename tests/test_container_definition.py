"""The Training Container definition keeps the milestone 2 decisions (ADR-0003, ADR-0006)."""

import re
from pathlib import Path

import yaml

DOCKER_DIR = Path(__file__).resolve().parents[1] / "env" / "docker"
PIP_FILES = ("requirements.txt", "requirements.lock.txt")
CUDA_CEILING = (12, 8)


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(filename):
    text = (DOCKER_DIR / filename).read_text(encoding="utf8")
    lines = [ln.split("#")[0].strip() for ln in text.splitlines()]
    return {normalize(name): version for name, version in (ln.split("==") for ln in lines if "==" in ln)}


def train_service():
    compose = yaml.safe_load((DOCKER_DIR / "compose.yaml").read_text(encoding="utf8"))
    return compose["services"]["train"]


def test_shared_packages_have_the_kaggle_runtime_version():
    kaggle = pins("kaggle-runtime.txt")
    for filename in PIP_FILES:
        ours = pins(filename)
        mismatched = {
            name: (v, kaggle[name]) for name, v in ours.items() if name in kaggle and v != kaggle[name]
        }
        assert not mismatched, f"{filename} differs from kaggle-runtime.txt (ours, kaggle): {mismatched}"


def test_loose_requirements_list_the_agreed_packages():
    agreed = {
        "numpy",
        "pandas",
        "pyarrow",
        "pydicom",
        "opencv-python-headless",
        "scikit-learn",
        "scipy",
        "pyyaml",
        "pillow",
        "timm",
        "albumentations",
        "pytest",
        "polars",
    }
    assert agreed <= set(pins("requirements.txt"))


def test_torch_is_absent_from_pip_files():
    for filename in PIP_FILES:
        names = set(pins(filename))
        assert not names & {"torch", "torchvision", "torchaudio"}, (
            f"{filename} would let pip replace the base image's torch"
        )


def test_base_image_is_pinned_by_digest_within_the_cuda_ceiling():
    dockerfile = (DOCKER_DIR / "Dockerfile").read_text(encoding="utf8")
    base = re.search(r"^FROM\s+(\S+)", dockerfile, re.MULTILINE).group(1)
    assert re.search(r"@sha256:[0-9a-f]{64}$", base), f"base image not pinned by digest: {base}"
    major, minor = re.search(r"cuda(\d+)\.(\d+)", base).groups()
    assert (int(major), int(minor)) <= CUDA_CEILING


def test_repo_is_the_only_bind_mount():
    volumes = train_service()["volumes"]
    binds = [v for v in volumes if v["type"] == "bind"]
    assert [b["target"] for b in binds] == ["/workspace"]
    assert binds[0]["source"] == "../.."


def test_no_share_path_anywhere():
    for filename in ("compose.yaml", "Dockerfile"):
        text = (DOCKER_DIR / filename).read_text(encoding="utf8")
        assert not re.search(r"\b[Zz]:", text), f"{filename} names Z: (hard rule 3)"


def test_service_runs_as_non_root_user():
    assert train_service()["user"] not in {None, "root", "0", "0:0"}


def test_lock_has_only_installable_pins():
    lines = (DOCKER_DIR / "requirements.lock.txt").read_text(encoding="utf8").splitlines()
    unpinned = [ln for ln in lines if ln and not ln.startswith("#") and "==" not in ln]
    assert not unpinned, f"Not installable outside this image: {unpinned}"
    assert len(lines) > 50, "lock is empty; refreeze it (env/docker/README.md)"
