# Prep Env (Windows conda)

Purpose: download the Raw Data to `Z:` and run the Preprocessing Pass into `cache/`. **The only environment that touches `Z:`.** Not for training (see `docs/adr/0002`).

## Where it lives

| What | Path |
|---|---|
| Env prefix | `D:\Vachuskuv_pruser\envs\rsna-prep` |
| conda package cache | `D:\Vachuskuv_pruser\conda\pkgs` |
| pip cache | `D:\Vachuskuv_pruser\conda\pip-cache` |

All three are set only inside `create.ps1` (process-level `CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `CONDA_ENVS_PATH`); no `.condarc` is created or modified. `C:` and `E:` are too full to host either the env or the cache (`docs/environment.md`).

## Create or update

    powershell -ExecutionPolicy Bypass -File env\windows-prep\create.ps1

Re-runnable: creates the env if absent, otherwise runs `conda env update` from `environment.yml`, then installs the repo package editable. Add `-Lock` to refreeze `requirements.lock.txt` after changing `environment.yml`. Removing a package from the yml does not uninstall it (conda does not prune pip packages); delete the prefix and re-run for a clean rebuild.

- `environment.yml`: loose specs (Python 3.12 + pip from conda-forge, everything else via pip). Edit this to add packages.
- `requirements.lock.txt`: `pip freeze` of the last successful install (its header says when a line was edited by hand pending a refreeze). Reproduce an exact env with
  `python -m pip install -r env\windows-prep\requirements.lock.txt` inside a fresh Python 3.12 env.

## Same arrays as the Training Container

numpy, OpenCV, pydicom and the pylibjpeg trio are pinned in `environment.yml` to the Training Container's versions (`env/docker/requirements.txt`; `tests/test_prep_env.py` checks both files), because the Cache built here must equal what the Submission computes. That is measured, not assumed: `raw-sample-hashes.tsv` holds one array hash per Series of the Raw Data sample, written in the Training Container by `scripts/hash_raw_sample.py --out`. After any change to this env, from the repo root:

    conda activate D:\Vachuskuv_pruser\envs\rsna-prep
    python scripts\hash_raw_sample.py --profile windows --check env\windows-prep\raw-sample-hashes.tsv

It prints `25 Series identical ...` and exits 0, or lists each differing Series with both sides' library versions and exits 1. Any difference blocks the full Preprocessing Pass. A change to the transform or its parameters changes the hashes: rewrite the file in the container in the same commit.

## Activate

    conda activate D:\Vachuskuv_pruser\envs\rsna-prep

Launch Claude Code from an activated shell so `ruff` is on `PATH` and the format-on-edit hook in `.claude/settings.json` becomes active. Git hooks (`nbstripout`, `ruff`) were installed with `pre-commit install` from this env.

## Before any download

In the same shell, so kagglehub's cache lands on `Z:` and not on `C:`:

    $env:KAGGLEHUB_CACHE = "Z:\Student\2025_Vachuska\RSNA\data\.kagglehub"
