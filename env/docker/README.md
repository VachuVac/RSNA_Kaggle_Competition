# Training Container

Base image: `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, pinned by digest, to match the Kaggle Runtime's torch 2.10.0+cu128 (ADR-0006; CUDA <= 12.8 is mandatory, see `docs/environment.md`). Library versions shared with the Kaggle Runtime are pinned to `kaggle-runtime.txt`. Claude Code comes from the native installer at a pinned version; no Node.

Mounts `D:\Vachuskuv_pruser\RSNA` at `/workspace` and nothing else. Never a `Z:` path (see `docs/adr/0003`). Named volumes `rsna-*` hold only rebuildable tool state (Claude login, shell history). The image and the repo hold no secrets; the running container holds the Claude credential (ADR-0007).

`kaggle-runtime.txt`: `pip freeze` plus environment header from a Kaggle GPU notebook, 2026-09-24, token lines removed.

`Dockerfile` and `compose.yaml` to be written at milestone 2 in `docs/PLAN.md`.
