# Training Container

Base image: `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, pinned by digest, to match the Kaggle Runtime's torch 2.10.0+cu128 (ADR-0006; CUDA <= 12.8 is mandatory, see `docs/environment.md`). Library versions shared with the Kaggle Runtime are pinned to `kaggle-runtime.txt`. Claude Code will come from the native installer at a pinned version; no Node.

Mounts `D:\Vachuskuv_pruser\RSNA` at `/workspace` and nothing else. Never a share-drive path (see `docs/adr/0003`). Named volumes `rsna-*` will hold only rebuildable tool state (Claude login, shell history). The image and the repo hold no secrets; the running container holds the Claude credential (ADR-0007).

`tests/test_container_definition.py` guards these decisions in the default suite.

Not built yet (later milestone 2 steps in `docs/PLAN.md`): Claude Code and the `rsna-*` volumes, JupyterLab, the DICOM decoders.

## Files

- `Dockerfile`: base image, git and procps, torchvision from the cu128 index, the pip requirements, the NVML hook. User `ubuntu` (UID 1000, from the base image). `RSNA_ENV=container`; `HF_HOME` and `TORCH_HOME` under `cache/pretrained/`, so downloaded weights persist on `D:`. The `rsna` package is imported from `/workspace/src` via `PYTHONPATH`; nothing from the repo is copied in (`.dockerignore` at the repo root admits only the files the build copies).
- `compose.yaml`: the `train` service. All GPUs, 64 GB shared memory, memlock unlimited, init, TTY, user `ubuntu`, working directory `/workspace`.
- `requirements.txt`: loose list. Edit this to add a package, then rebuild and refreeze the lock. torch and torchvision are never listed here.
- `requirements.lock.txt`: `pip freeze` inside the built image (torch, torchvision and torchaudio excluded), used as a pip constraints file on the next build. The build also uses `kaggle-runtime.txt` as constraints and re-requests the base image's own packages, so every package the Kaggle Runtime also has ends up at Kaggle's version.
- `wsl_nvml_first.py` + `.pth`: installed into the image's site-packages; initialises NVML at every Python start, because the first `cuInit` segfaults with all four GPUs visible otherwise (`docs/environment.md`). Do not remove it without rerunning the check with four GPUs.
- `kaggle-runtime.txt`: `pip freeze` plus environment header from a Kaggle GPU notebook, 2026-09-24, token lines removed. Source of truth for version pins.

## Start a shell

From the repo root, in PowerShell or Git Bash:

    docker compose -f env/docker/compose.yaml run --rm train

The first run builds the image `rsna-train:dev`. Then check the container:

    python scripts/check_container.py

It prints CUDA (availability, devices, torch and CUDA versions) and write access to `/workspace` as Markdown, and exits 1 if either fails.

## Rebuild and refreeze the lock

After editing `requirements.txt` or the `Dockerfile`:

    docker compose -f env/docker/compose.yaml build train
    docker compose -f env/docker/compose.yaml run --rm -T train sh -c "{ head -n1 env/docker/requirements.lock.txt; pip freeze --exclude torch --exclude torchvision --exclude torchaudio --exclude rsna; } > /tmp/lock && mv /tmp/lock env/docker/requirements.lock.txt"

If a new package's dependencies conflict with the old lock, reset the lock to its header line, build, and refreeze. Commit both files together.
