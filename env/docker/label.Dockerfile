# syntax=docker/dockerfile:1
# Label image: vLLM for the Derived Labels pass (milestone 6), separate from the Training Container,
# which stays matched to the Kaggle Runtime (ADR-0006). vLLM 0.11.0 is the last release whose official
# image is built on CUDA 12.8 (12.8.1, torch 2.8.0+cu128); from 0.11.1 on they are CUDA >= 12.9, which
# driver 573.24 rejects (hard rule 4). Ubuntu 22.04, Python 3.12. Holds no secret and no copy of the
# repo: the repo is bind-mounted at /workspace by compose.yaml, and the weights live in /workspace/weights.
FROM vllm/vllm-openai:v0.11.0@sha256:014a95f21c9edf6abe0aea6b07353f96baa4ec291c427bb1176dc7c93a85845c

# The tag names no CUDA version, so the build fails here if the digest ever pointed elsewhere.
RUN python3 -c "import torch, vllm; assert torch.version.cuda == '12.8', torch.version.cuda; assert vllm.__version__ == '0.11.0', vllm.__version__"

# For rsna.data.tables and the status table (parquet), at the Training Container's versions.
RUN uv pip install --system pandas==2.3.3 pyarrow==24.0.0

# Without this, the first cuInit segfaults when all four GPUs are visible (docs/environment.md); vLLM's
# engine runs in its own process, which the .pth covers too.
COPY env/docker/wsl_nvml_first.py env/docker/wsl_nvml_first.pth /tmp/nvml/
RUN mv /tmp/nvml/* "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/" \
    && rmdir /tmp/nvml

# The base image has no user ubuntu (22.04); UID 1000 matches the Training Container's.
RUN useradd --create-home --uid 1000 --shell /bin/bash ubuntu

# No usage statistics or telemetry. vLLM's and Triton's compile caches persist on D: across run --rm.
ENV RSNA_ENV=container \
    PYTHONPATH=/workspace/src \
    HF_HOME=/workspace/cache/pretrained/huggingface \
    VLLM_CACHE_ROOT=/workspace/cache/vllm \
    TRITON_CACHE_DIR=/workspace/cache/vllm/triton \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

USER ubuntu
WORKDIR /workspace
# The base image starts vLLM's API server; this service runs scripts and a shell instead.
ENTRYPOINT []
CMD ["bash"]
