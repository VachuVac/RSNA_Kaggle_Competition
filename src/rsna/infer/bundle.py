"""The Kaggle bundle: the dataset folders the Submission notebook needs, and their use on Kaggle.

The Submission notebook runs offline in the Kaggle Runtime, so everything it needs beyond the
Kaggle Runtime arrives as private Kaggle datasets that the developer uploads (the containers hold
no Kaggle credential). `build_bundle` writes two folders, one per dataset: the code (the `rsna`
package, `configs/` and the trained Cache version's `params.json`, so inference uses the
transform parameters the model was trained on, docs/adr/0008) and the DICOM decoder wheels the
Kaggle Runtime lacks, at the versions pinned in `env/docker/requirements.txt` and built for its
CPython 3.12 on manylinux x86_64. `build_checkpoints_bundle` writes the third: the `best` model of
every run unit of one or more training runs, which `rsna.infer.ensemble` loads. Each folder
carries a marker file so the notebook finds it under `/kaggle/input` whatever the dataset is
called or wherever Kaggle mounts it (`find_dataset`); `install_wheels` installs the wheels with
no index and fails loudly when an installed version differs from the bundled one.
"""

import importlib
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.utils import canonicalize_name, parse_wheel_filename

log = logging.getLogger(__name__)

CODE_DATASET = "rsna-knee-code"
WHEELS_DATASET = "rsna-knee-wheels"
CODE_MARKER = "rsna-code-bundle.json"
WHEELS_MARKER = "rsna-wheels-bundle.json"
CHECKPOINTS_DATASET = "rsna-knee-checkpoints"
CHECKPOINTS_MARKER = "rsna-checkpoints-bundle.json"
# What a checkpoints dataset keeps of a unit's `best.pt`: the model, not the optimizer.
BUNDLED_CHECKPOINT_KEYS = ("model_state_dict", "cfg", "epoch", "cv_auc")
# `data` keys that are not model inputs, so ensembled runs may differ in them.
NOT_INPUTS = ("targets",)
REQUIREMENTS = Path("env/docker/requirements.txt")
# pydicom decodes JPEG Lossless and JPEG 2000 through these (rsna.data.raw.decode_slice).
DECODER_PACKAGES = ("pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg")
CACHE_DIR = "cache"
COPIED_TREES = (("src/rsna", "*.py"), ("configs", "*.yaml"))
# The Kaggle Runtime (env/docker/kaggle-runtime.txt): CPython 3.12 on x86_64 Linux. manylinux_2_17
# is the oldest glibc a wheel may need, so any glibc the Kaggle Runtime moves to still runs it.
PYTHON_TAGS = ("cp312", "py3")
ABI_TAGS = ("cp312", "abi3", "none")
MAX_GLIBC = (2, 17)
LEGACY_MANYLINUX = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}
PIP_TARGET = [
    "--only-binary=:all:",
    "--no-deps",
    "--python-version", "3.12",
    "--implementation", "cp",
    "--abi", "cp312",
    "--platform", "manylinux_2_17_x86_64",
]  # fmt: skip
# Depths below the input root searched for a marker: Kaggle mounts a dataset at
# `/kaggle/input/<slug>`, and in newer notebooks at `/kaggle/input/datasets/<owner>/<slug>`.
MARKER_PATTERNS = ("*/{}", "*/*/*/{}")

# (requirement specifiers such as `pylibjpeg==2.1.0`, destination directory) -> None; writes wheels.
Download = Callable[[list[str], Path], None]


def download_wheels(requirements: list[str], dest: Path) -> None:
    """Download one wheel per requirement for the Kaggle Runtime into `dest`, without dependencies.

    Runs `pip download` for CPython 3.12 manylinux_2_17 x86_64; needs internet.

    Raises:
        subprocess.CalledProcessError: pip failed (no network, no such wheel).
    """
    command = [sys.executable, "-m", "pip", "download", *PIP_TARGET, "--dest", str(dest), *requirements]
    subprocess.run(command, check=True, capture_output=True, text=True)


def build_bundle(
    repo: Path,
    cache_version: Path,
    out: Path,
    *,
    git_commit: str | None,
    download: Download = download_wheels,
) -> dict:
    """Write the code and wheels dataset folders under `out` and return the code marker.

    `out/CODE_DATASET` gets `src/rsna/**/*.py` and `configs/**/*.yaml` from `repo`, the
    `params.json` of `cache_version` (a Cache version directory) at
    `cache/<version name>/params.json`, and `CODE_MARKER` (`git_commit`, `cache_version` name,
    `wheels` as `{package: version}`). `out/WHEELS_DATASET` gets one wheel per
    `DECODER_PACKAGES` entry at its version pinned in `repo/env/docker/requirements.txt`, fetched
    by `download`, and `WHEELS_MARKER` (`{package: version}`). Each folder is also written as
    `out/<dataset>.zip`, the file to upload. Folders and zips are replaced whole, so a rebuild
    leaves nothing stale; the rest of `out` is untouched.

    Raises:
        FileNotFoundError: `cache_version` has no `params.json`.
        ValueError: a decoder package is not pinned with `==`, or the downloaded wheels are not
            exactly one per package at its pinned version for the Kaggle Runtime.
    """
    # Not at module level: the notebook imports this module before the decoders are installed,
    # and rsna.data imports pydicom, which looks for decoders only once (`install_wheels`).
    from rsna.data.cache import PARAMS_FILE

    params = cache_version / PARAMS_FILE
    if not params.is_file():
        raise FileNotFoundError(f"{params} does not exist; is {cache_version} a Cache version?")
    pins = pinned_versions(repo / REQUIREMENTS)

    code = _fresh(out / CODE_DATASET)
    for tree, pattern in COPIED_TREES:
        for source in sorted((repo / tree).rglob(pattern)):
            target = code / source.relative_to(repo)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    bundled_params = code / CACHE_DIR / cache_version.name / PARAMS_FILE
    bundled_params.parent.mkdir(parents=True)
    shutil.copy2(params, bundled_params)

    wheels = _fresh(out / WHEELS_DATASET)
    download([f"{name}=={pin}" for name, pin in pins.items()], wheels)
    _check_wheels(wheels, pins)
    _write_json(wheels / WHEELS_MARKER, pins)

    marker = {"git_commit": git_commit, "cache_version": cache_version.name, "wheels": pins}
    _write_json(code / CODE_MARKER, marker)
    for folder in (code, wheels):
        _zip(folder)
    log.info(
        "bundle in %s: code at %s, Cache version %s, wheels %s", out, git_commit, cache_version.name, pins
    )
    return marker


def build_checkpoints_bundle(run_dirs: list[Path], out: Path, *, cache_version: str) -> dict:
    """Write the checkpoints dataset folder `out/CHECKPOINTS_DATASET` and return its marker.

    Every run unit (fold x seed of the run's `config.yaml`) of each run directory in `run_dirs`
    (`checkpoints/<experiment id>/`, `rsna.train.run`) contributes its `best.pt` as
    `<experiment id>-fold<f>-seed<s>.pt`: a dict of `BUNDLED_CHECKPOINT_KEYS` (fp32 weights, the
    merged config, the 0-based epoch, its fold-validation macro AUC) plus `experiment`, `fold`
    and `seed`; optimizer and scheduler state are dropped. `CHECKPOINTS_MARKER` holds the Cache
    version the runs were trained on (`cache_version`), their shared model inputs (`data`, the
    config's `data` section without `targets`), their shared Finding proxies (`proxies`, from
    each run directory's `config.yaml`, `rsna.train.proxies`) and one entry per unit (`file`,
    `experiment`, `fold`, `seed`, `epoch`, `cv_auc`, null when NaN) in run then unit order. The
    folder is also zipped as `out/<dataset>.zip` and replaced whole on a rebuild. Loads the
    checkpoints on the CPU.
    `cache_version` is the Cache version name whose `params.json` the code dataset carries; the
    runs must have been trained on it. Nothing is written when anything is refused.

    Raises:
        FileNotFoundError: a unit has no `best.pt` (not trained, or stopped before its first
            epoch ended).
        ValueError: the runs differ in their model inputs (Cache version, Slices per Series,
            Series per Study), so one transform and one Series choice cannot serve them all, or
            in their Finding proxies, or they were trained on another Cache version than
            `cache_version`.
    """
    import torch
    import yaml

    from rsna.train.config import CONFIG_FILE
    from rsna.train.proxies import finding_proxies
    from rsna.train.run import BEST_FILE, unit_dir, units

    configs = {run: yaml.safe_load((run / CONFIG_FILE).read_text(encoding="utf8")) for run in run_dirs}
    inputs = {run: _model_inputs(cfg) for run, cfg in configs.items()}
    first = inputs[run_dirs[0]]
    for run, data in inputs.items():
        if differing := sorted(k for k in first.keys() | data.keys() if first.get(k) != data.get(k)):
            raise ValueError(f"{run} and {run_dirs[0]} differ in model inputs {differing}")
    proxies = {run: finding_proxies(cfg) for run, cfg in configs.items()}
    if any(p != proxies[run_dirs[0]] for p in proxies.values()):
        named = {run.name: p for run, p in proxies.items()}
        raise ValueError(f"the runs differ in predict.proxies: {named}")
    if first["cache_version"] != cache_version:
        raise ValueError(
            f"{run_dirs[0]} was trained on Cache version {first['cache_version']}, the code bundle "
            f"carries {cache_version}"
        )
    missing = [
        unit_dir(run, *unit) / BEST_FILE
        for run, cfg in configs.items()
        for unit in units(cfg)
        if not (unit_dir(run, *unit) / BEST_FILE).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"no best checkpoint at {[str(p) for p in missing]}")

    folder = _fresh(out / CHECKPOINTS_DATASET)
    entries = []
    for run, cfg in configs.items():
        for fold, seed in units(cfg):
            best = torch.load(unit_dir(run, fold, seed) / BEST_FILE, map_location="cpu", weights_only=False)
            name = f"{run.name}-fold{fold}-seed{seed}.pt"
            unit = {"experiment": run.name, "fold": fold, "seed": seed}
            torch.save({key: best[key] for key in BUNDLED_CHECKPOINT_KEYS} | unit, folder / name)
            cv_auc = None if math.isnan(best["cv_auc"]) else float(best["cv_auc"])
            entries.append({"file": name, **unit, "epoch": best["epoch"], "cv_auc": cv_auc})
    marker = {
        "cache_version": first["cache_version"],
        "data": first,
        "proxies": proxies[run_dirs[0]],
        "units": entries,
    }
    _write_json(folder / CHECKPOINTS_MARKER, marker)
    _zip(folder)
    log.info("checkpoints bundle in %s: %d units of %s", folder, len(entries), [r.name for r in run_dirs])
    return marker


def check_proxies_reported(run_dir: Path, experiment: Path) -> None:
    """Refuse a run directory whose report predates its experiment config's Finding proxies.

    The checkpoints marker takes the proxies from `run_dir/config.yaml`, which `rsna.train.run`
    rewrites when it reports; an experiment config `experiment` edited since then would put
    proxies in the Submission that the external check never scored.

    Raises:
        ValueError: the proxies of `experiment` (merged over the base) and of the run's stored
            config differ; rerun `scripts/train.py --config <experiment>` to report again.
    """
    import yaml

    from rsna.train.config import CONFIG_FILE, load_config
    from rsna.train.proxies import finding_proxies

    configured = finding_proxies(load_config(experiment))
    stored = finding_proxies(yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf8")))
    if configured != stored:
        raise ValueError(
            f"{experiment} sets predict.proxies {configured}, but {run_dir} was reported with {stored}: "
            f"rerun scripts/train.py --config {experiment} (finished units only report again)"
        )


def pinned_versions(requirements: Path, packages: tuple[str, ...] = DECODER_PACKAGES) -> dict[str, str]:
    """`{package: version}` for `packages`, from their `name==version` lines in `requirements`.

    Raises:
        ValueError: a package has no `==` pin there.
    """
    pins = {}
    for line in requirements.read_text(encoding="utf8").splitlines():
        if match := re.fullmatch(r"\s*([A-Za-z0-9._-]+)\s*==\s*([^\s#;]+).*", line):
            pins[canonicalize_name(match[1])] = match[2]
    if missing := [p for p in packages if canonicalize_name(p) not in pins]:
        raise ValueError(f"{requirements} pins no version for {missing}")
    return {p: pins[canonicalize_name(p)] for p in packages}


def find_dataset(input_root: Path, marker: str) -> Path:
    """The directory under `input_root` (e.g. `/kaggle/input`) that holds the file `marker`.

    Looks one and three levels down only (`MARKER_PATTERNS`), so the competition's test tree is
    never walked.

    Raises:
        FileNotFoundError: no such directory: the dataset is not attached.
        RuntimeError: more than one: two versions of a dataset are attached.
    """
    found = sorted({p.parent for pattern in MARKER_PATTERNS for p in input_root.glob(pattern.format(marker))})
    if not found:
        raise FileNotFoundError(f"no {marker} under {input_root}: attach the dataset that holds it")
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} datasets hold {marker}, attach one: {[str(p) for p in found]}")
    return found[0]


def install_wheels(wheels: Path) -> dict[str, str]:
    """Install the wheels of a wheels dataset folder with no index and return `{package: version}`.

    Reads the packages and versions from `wheels/WHEELS_MARKER`. Where any is missing or at
    another version, runs `pip install --no-index --no-deps --find-links wheels` for them, then
    checks the installed versions; where all are already installed at those versions (the
    Training Container, whose Python refuses pip installs), installs nothing. Call it before
    anything imports pydicom, which looks for its decoders only once.

    Raises:
        RuntimeError: pip failed, or a package is missing or at another version afterwards; the
            message holds pip's output.
    """
    pins: dict[str, str] = json.loads((wheels / WHEELS_MARKER).read_text(encoding="utf8"))
    installed = _installed_versions(pins)
    if installed == pins:
        log.info("decoder wheels already installed: %s", installed)
        return installed
    requirements = [f"{name}=={pin}" for name, pin in pins.items()]
    command = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", str(wheels)]
    result = subprocess.run([*command, *requirements], capture_output=True, text=True, check=False)
    importlib.invalidate_caches()
    installed = _installed_versions(pins)
    if result.returncode != 0 or installed != pins:
        raise RuntimeError(
            f"offline install from {wheels} failed: wanted {pins}, installed {installed}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    log.info("decoder wheels installed offline: %s", installed)
    return installed


def _installed_versions(pins: dict[str, str]) -> dict[str, str | None]:
    installed = {}
    for name in pins:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return installed


def _check_wheels(wheels: Path, pins: dict[str, str]) -> None:
    problems = []
    found: dict[str, list[str]] = {}
    for path in sorted(wheels.glob("*.whl")):
        name, wheel_version, _, tags = parse_wheel_filename(path.name)
        found.setdefault(name, []).append(path.name)
        pin = pins.get(name)
        if pin is None:
            problems.append(f"{path.name} is not a decoder wheel")
        elif str(wheel_version) != pin:
            problems.append(f"{path.name} is {name} {wheel_version}, not the pinned {pin}")
        if not any(_runs_on_kaggle(tag.interpreter, tag.abi, tag.platform) for tag in tags):
            problems.append(f"{path.name} does not run on CPython 3.12 manylinux_2_17 x86_64")
    for name in pins:
        if len(found.get(canonicalize_name(name), [])) != 1:
            problems.append(f"{name}: {len(found.get(canonicalize_name(name), []))} wheels, expected 1")
    if problems:
        raise ValueError(f"wheels in {wheels}: " + "; ".join(problems))


def _runs_on_kaggle(interpreter: str, abi: str, platform: str) -> bool:
    if interpreter not in PYTHON_TAGS or abi not in ABI_TAGS:
        return False
    if platform == "any":
        return True
    legacy = re.fullmatch(r"(manylinux\d+)_x86_64", platform)
    if legacy and legacy[1] in LEGACY_MANYLINUX:
        return LEGACY_MANYLINUX[legacy[1]] <= MAX_GLIBC
    glibc = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", platform)
    return bool(glibc) and (int(glibc[1]), int(glibc[2])) <= MAX_GLIBC


def _zip(folder: Path) -> None:
    # Not Windows PowerShell's Compress-Archive: it can write backslashes in entry names, which
    # Kaggle's unpacking keeps as part of flat file names, so the package layout would be lost.
    with zipfile.ZipFile(folder.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            archive.write(path, path.relative_to(folder).as_posix())


def _model_inputs(cfg: dict) -> dict:
    return {key: value for key, value in cfg["data"].items() if key not in NOT_INPUTS}


def _fresh(directory: Path) -> Path:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def _write_json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
