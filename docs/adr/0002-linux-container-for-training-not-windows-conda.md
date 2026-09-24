# Train in a Linux Docker container, not a Windows conda env

Windows was the fallback when no local disk was available. It is rejected for training because PyTorch distributed on Windows supports only Gloo (NCCL does not exist on Windows), which effectively caps a run at one of the four A5000s; `torch.compile`/Triton on Windows is still work-in-progress as of 2026; and flash-attention, xformers and DeepSpeed are Linux-first. Docker Desktop (WSL2 backend) is officially unsupported on Windows Server but works here with GPU passthrough verified for all four GPUs.

A small Windows conda env (the Prep Env) is kept for download and the Preprocessing Pass only, because it is the only environment that can see `Z:`.

**Considered options**: conda-only on Windows (one GPU, no compile), WSL distro directly (would work, but Docker gives an image reproducible from a commit). The image itself never runs on Kaggle: a Submission runs in the Kaggle Runtime, and what carries over is the torch, CUDA and library versions (ADR-0006).
