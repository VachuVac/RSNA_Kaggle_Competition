# syntax=docker/dockerfile:1
# Training Container. Base matches the Kaggle Runtime: torch 2.10.0+cu128, Python 3.12 (ADR-0006);
# CUDA must stay <= 12.8 for driver 573.24 (hard rule 4). Holds no secret and no copy of the repo:
# the repo is bind-mounted at /workspace by compose.yaml.
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca

# g++: torch.compile's inductor builds CPU-side C++ even for a GPU model, and the base has only gcc
# (InvalidCxxCompiler at the first compiled step, milestone 5 ticket 10).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl jq ripgrep ca-certificates procps less g++ \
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
# versions of those ever differ from the base's, the contract test says so instead. JupyterLab and
# its jupyter-lsp are local only (never in the Submission notebook), so they stay current.
COPY env/docker/requirements.txt env/docker/requirements.lock.txt env/docker/kaggle-runtime.txt /tmp/pip/
RUN --mount=type=cache,target=/root/.cache/pip \
    cd /tmp/pip \
    && grep -E '^[A-Za-z0-9_.-]+==' kaggle-runtime.txt | grep -vE '^(torch|torchvision|torchaudio|jupyterlab|jupyter-lsp)==' > kaggle.txt \
    && pip freeze | grep -oE '^[A-Za-z0-9_.-]+' | grep -vE '^(torch|torchvision|torchaudio|triton|nvidia-.*)$' > base.txt \
    && pip install -r requirements.txt -r base.txt -c requirements.lock.txt -c kaggle.txt \
    && rm -rf /tmp/pip

# Without this, the first cuInit segfaults when all four GPUs are visible (docs/environment.md).
# The site-packages path is the base image's Python 3.12, fixed by the digest pin.
COPY env/docker/wsl_nvml_first.py env/docker/wsl_nvml_first.pth /usr/local/lib/python3.12/dist-packages/

# ruff for the post-edit hook in .claude/settings.json, at the pre-commit revision. A standalone
# binary, not a pip package: the Kaggle Runtime ships an older ruff, and the pip set holds Kaggle's.
COPY --from=ghcr.io/astral-sh/ruff:0.16.7@sha256:c811563e4df1a84b563e6324f357564fcd3dd4bdeb0924409ee909147c978d91 /ruff /usr/local/bin/ruff

# git on the Windows bind mount: /workspace is owned by root, not ubuntu, and NTFS shows every file
# as executable. The Container Agent commits under its own name and has no credential, so a push
# fails at once instead of prompting (ADR-0007). The hooks in .git/hooks belong to Windows; the
# container runs its own (git-hooks/pre-commit says why).
COPY --chmod=755 env/docker/git-hooks/pre-commit /usr/local/share/rsna-git-hooks/
RUN git config --system --add safe.directory /workspace \
    && git config --system core.fileMode false \
    && git config --system core.hooksPath /usr/local/share/rsna-git-hooks \
    && git config --system user.name "Vachuska (Container Agent)" \
    && git config --system user.email vachuvac@cvut.cz

# Mount points of the rsna-* named volumes (compose.yaml). A new volume takes the owner of the image
# directory it mounts over, so ubuntu must own them here.
RUN mkdir -p /home/ubuntu/.claude /commandhistory \
    && chown ubuntu:ubuntu /home/ubuntu/.claude /commandhistory

# The rsna package is imported from the bind mount, not installed, so the image holds no repo code.
ENV RSNA_ENV=container \
    PYTHONPATH=/workspace/src \
    HF_HOME=/workspace/cache/pretrained/huggingface \
    TORCH_HOME=/workspace/cache/pretrained/torch \
    GIT_TERMINAL_PROMPT=0 \
    HISTFILE=/commandhistory/.bash_history \
    PROMPT_COMMAND="history -a"

USER ubuntu

# The Container Agent (ADR-0007): native installer, no Node. Pinned with the updater off, since an
# update would land in the container's writable layer and vanish with it.
ARG CLAUDE_CODE_VERSION=2.1.281
RUN curl -fsSL https://claude.ai/install.sh | bash -s ${CLAUDE_CODE_VERSION}
ENV PATH=/home/ubuntu/.local/bin:$PATH \
    DISABLE_AUTOUPDATER=1 \
    CLAUDE_CONFIG_DIR=/home/ubuntu/.claude
RUN claude --version | grep -F "${CLAUDE_CODE_VERSION}"

# The git hook in .git/hooks runs pre-commit, and its Windows python path does not exist here. The hook
# environments are built now so a commit needs no network; a rebuild picks up a new config.
COPY --chown=ubuntu:ubuntu .pre-commit-config.yaml /tmp/hooks/
RUN cd /tmp/hooks && git init -q && pre-commit install-hooks && rm -rf /tmp/hooks

WORKDIR /workspace
