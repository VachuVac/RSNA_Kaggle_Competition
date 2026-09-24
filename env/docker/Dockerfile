# syntax=docker/dockerfile:1
# Training Container. Base matches the Kaggle Runtime: torch 2.10.0+cu128, Python 3.12 (ADR-0006);
# CUDA must stay <= 12.8 for driver 573.24 (hard rule 4). Holds no secret and no copy of the repo:
# the repo is bind-mounted at /workspace by compose.yaml.
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca

RUN apt-get update \
    && apt-get install -y --no-install-recommends git procps \
    && rm -rf /var/lib/apt/lists/*

# The base image's torch lives in the system Python, which Ubuntu 24.04 guards (PEP 668); this
# image is that Python's only user. An ARG applies to the build steps only.
ARG PIP_BREAK_SYSTEM_PACKAGES=1

# torchvision at the Kaggle Runtime's version, from the cu128 index; --no-deps so this line can
# never touch torch. Its own deps (numpy, pillow) come pinned from requirements.txt below.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchvision==0.25.0+cu128

# Every installed package that the Kaggle Runtime also has is held to Kaggle's version (ADR-0006):
# kaggle-runtime.txt's plain pins become constraints, and the base image's own packages are
# re-requested so pip moves them onto those constraints too. The torch family (torch, torchvision,
# torchaudio) and torch's own CUDA wheels (nvidia-*, triton) are never re-resolved; if Kaggle's
# versions of those ever differ from the base's, the contract test says so instead.
COPY env/docker/requirements.txt env/docker/requirements.lock.txt env/docker/kaggle-runtime.txt /tmp/pip/
RUN --mount=type=cache,target=/root/.cache/pip \
    cd /tmp/pip \
    && grep -E '^[A-Za-z0-9_.-]+==' kaggle-runtime.txt | grep -vE '^(torch|torchvision|torchaudio)==' > kaggle.txt \
    && pip freeze | grep -oE '^[A-Za-z0-9_.-]+' | grep -vE '^(torch|torchvision|torchaudio|triton|nvidia-.*)$' > base.txt \
    && pip install -r requirements.txt -r base.txt -c requirements.lock.txt -c kaggle.txt \
    && rm -rf /tmp/pip

# Without this, the first cuInit segfaults when all four GPUs are visible (docs/environment.md).
# The site-packages path is the base image's Python 3.12, fixed by the digest pin.
COPY env/docker/wsl_nvml_first.py env/docker/wsl_nvml_first.pth /usr/local/lib/python3.12/dist-packages/

# The rsna package is imported from the bind mount, not installed, so the image holds no repo code.
ENV RSNA_ENV=container \
    PYTHONPATH=/workspace/src \
    HF_HOME=/workspace/cache/pretrained/huggingface \
    TORCH_HOME=/workspace/cache/pretrained/torch

USER ubuntu
WORKDIR /workspace
