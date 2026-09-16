# Training Container

Base image: `pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime` (CUDA <= 12.8 is mandatory; see `docs/environment.md`). Adds JupyterLab, MONAI, timm, albumentations, opencv-python-headless, scikit-learn, pyyaml.

Mounts `D:\Vachuskuv_pruser\RSNA` at `/workspace` and nothing else. Never a `Z:` path (see `docs/adr/0003`).

`Dockerfile` and `compose.yaml` to be written at milestone 2 in `docs/PLAN.md`.
