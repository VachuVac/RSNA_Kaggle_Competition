# Environment

The machine, its drives, Docker, and the measured facts that shaped the architecture. Facts verified on 2026-09-16 unless dated otherwise. Decisions built on them are in `docs/adr/`.

## Machine

| | |
|---|---|
| OS | Windows Server 2022 Standard (10.0.20348) |
| Hardware | Supermicro AS-4124GS-TNR, physical |
| CPU | 2× AMD EPYC 7F52 16-core: 32 cores / 64 threads |
| RAM | ~576 GB |
| GPU | 4× NVIDIA RTX A5000, 24 GB each, **WDDM** driver model |
| NVIDIA driver | 573.24 → **CUDA 12.8 ceiling** for containers |
| User | `ms\vachuvac`, has admin rights (corrected 2026-10-08; this line said otherwise before) |
| Python (host) | `E:\ProgramData\anaconda3` (conda, Python 3.12) |

## Drives

| Drive | Type | Free | Use |
|---|---|---|---|
| `C:` | local, system | ~19 GB | avoid; nearly full |
| `D:` | local | ~211 GB | **working root** `D:\Vachuskuv_pruser` |
| `E:` | local | ~20 GB | too small; hosts anaconda |
| `F:` | local | ~128 GB | **off-limits** (someone else's, by agreement) |
| `Z:` | SMB share `\\147.32.72.106\16122` | ~25 TB | **raw data only** |

## Where things live

| What | Path |
|---|---|
| Code, docs, configs, notebooks | `D:\Vachuskuv_pruser\RSNA` |
| Cache (preprocessed, ~54–84 GB) | `D:\Vachuskuv_pruser\RSNA\cache` |
| Checkpoints, submissions | `D:\Vachuskuv_pruser\RSNA\checkpoints`, `...\submissions` |
| Docker WSL virtual disk | `D:\Vachuskuv_pruser\DockerDesktopWSL` |
| Prep Env (conda prefix) | `D:\Vachuskuv_pruser\envs\rsna-prep` (built by `env/windows-prep/create.ps1`) |
| conda / pip package caches | `D:\Vachuskuv_pruser\conda\pkgs`, `D:\Vachuskuv_pruser\conda\pip-cache` |
| **Raw Data (570 GB, single copy)** | `Z:\Student\2025_Vachuska\RSNA\data` |
| Raw Data sample (≤ 1 GB, the one exception to hard rule 1) | `D:\Vachuskuv_pruser\RSNA\cache\raw-sample` |
| kagglehub cache | `Z:\Student\2025_Vachuska\RSNA\data\.kagglehub` (set `KAGGLEHUB_CACHE`) |
| Docker CLI | `C:\Users\vachuvac\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe` |
| Docker settings | `C:\Users\vachuvac\AppData\Roaming\Docker\settings-store.json` |

## Measured disk performance (2026-09-16)

| Operation | `Z:` (SMB) | local | Penalty |
|---|---|---|---|
| Sequential read | 104 MB/s | 1648 MB/s | 16× |
| Sequential write | 85 MB/s | 274 MB/s | 3× |
| Create small files | 140/s | 2026/s | 14× |
| `stat()` | 305/s | 22 100/s | **72×** |
| Open + read small file | 71/s | 905/s | 13× |
| Hardlinks / symlinks | yes / no (needs admin) | yes / no | |

`Z:` is bandwidth-adequate (~1 Gbps saturated) but **latency-bound**. Anything touching many small files on `Z:` (per-slice reads, directory walks, conda envs) is slow by 1–2 orders of magnitude. Reduce round-trips; bandwidth is not the lever.

## Docker Desktop

- v4.91.0, engine 29.8.0, per-user install, WSL2 backend. Officially unsupported on Windows Server, but works.
- Engine sees 64 CPUs, ~283 GB RAM.
- **GPU passthrough works**: `docker run --gpus all nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi` lists all four A5000s. Works because GPUs are WDDM; TCC GPUs are invisible to WSL2.
- **With all four GPUs visible, the first `cuInit` in a process segfaults unless NVML was initialised first in that process** (measured 2026-09-24 in `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`). A bare `ctypes` `cuInit(0)` on the driver's `libcuda.so.1` crashes 6/6 times, and 6/6 succeed after `nvmlInit_v2(); nvmlShutdown()`. No torch is involved, so it is the WSL2 GPU-PV driver stack, not CUDA 12.8 (inferred; a cu12.6 image was not retested). With 1–3 GPUs visible it is intermittent (`CUDA_VISIBLE_DEVICES=0,1,2` passed, `1,2,3` crashed with a double free). In torch it shows as a segfault in `torch.cuda.is_available()` or at the first CUDA tensor. The Training Container works around it with `env/docker/wsl_nvml_first.pth`, which initialises NVML at every interpreter start (~50 ms). Any other image run on this machine needs the same, or must call `torch.cuda.device_count()` before any other CUDA call.
- **Hiding every GPU breaks torch autograd** (measured 2026-10-02, milestone 5 ticket 05). With `CUDA_VISIBLE_DEVICES=` (empty), `(torch.zeros(2, requires_grad=True) * 2).sum().backward()` aborts the interpreter with `free(): unaligned chunk detected in tcache 2`. The same line works with the variable unset or naming GPUs. The cause is presumably the same WSL2 GPU-PV stack, which was not investigated further. Hence hard rule 9: never set it empty; name GPUs or leave it unset. `tests/conftest.py` refuses to start the suite with it empty.
- **NCCL across the four GPUs fails at init unless `NCCL_CUMEM_ENABLE=0`** (measured 2026-09-24 by `scripts/check_container.py`, NCCL 2.27.5 in torch 2.10.0+cu128). The plain run and one with `NCCL_P2P_DISABLE=1` both stop with `NCCL WARN Cuda failure 999 'unknown error'` at `include/alloc.h:237`, NCCL's cuMem (`cuMemCreate`) allocator, which WSL2's GPU-PV driver evidently does not support (inferred from the failure site). With `NCCL_CUMEM_ENABLE=0` the all-reduce completes over shared memory (`SHM/direct/direct`); NCCL finds no P2P path between the GPUs under WSL2, so `NCCL_P2P_DISABLE` changes nothing. Bus bandwidth ~4 GB/s on 100 MiB. Pinned host memory works on all four ranks. The variable is not built into the image; multi-GPU training must set it.
- **Pinned host memory runs out long before RAM does under WSL2** (measured 2026-10-05, milestone 5 ticket 07). Training on 3 GPUs with `pin_memory=True` DataLoaders failed in epoch 2 with `CUDA error: out of memory` in the pin memory thread of one rank: each epoch's loaders leave pinned buffers of new sizes in torch's host cache. The small pinned allocations of `scripts/check_container.py` pass. Training loaders do not pin (`rsna.train.run`). The same limit hits `torch.compile`'s autotuning, which saves the tensors a kernel overwrites to pinned memory when they exceed the GPU's peak minus current allocation: `rsna.train.run._autotune_headroom` raises the peak before compiled code runs (4 GiB was enough for ConvNeXt-T; ConvNeXt V2-T's GRN backward failed with `CUDA error: out of memory` in `copy_args_to_cpu_if_needed`, 2026-10-09; 12 GiB, released with `empty_cache`, passes both 013 and 014 smokes).
- **While a queue job trains, the development container gets no CUDA context on any GPU** (observed 2026-10-09, milestone 7 ticket 07). With 012 training on GPUs 1–3 in `rsna-queue-job`, every CUDA call in the development container failed with `CUDA error: out of memory`, also on the idle GPU 0 (0.9 of 24 GiB used) and also with one GPU visible; a bare `ctypes` `cuCtxCreate_v2` on `libcuda.so.1` returned 2 (`CUDA_ERROR_OUT_OF_MEMORY`) right after a successful `cuInit`. The same container had trained on GPUs 1–3 at 07:20 UTC, before the job started at 09:20. VM RAM was not short (~207 GB free, `vm.overcommit_memory` 1); the cause, presumably a host-side WSL2 GPU-PV limit, was not investigated. So fit checks and smoke tests cannot run beside a queue job: queue them as jobs (a `9NN-...-smoke` copy with `--limit 8 --epochs 1`) or run them between queue runs.
- The WSL VM mounts `C:`, `D:`, `E:`, `F:` only. `Z:` is a per-user mapped drive (DriveType=4) and is **not** visible; a bind mount of a `Z:` path **silently mounts an empty directory**. If a container sees no data, check this first.
- Virtual disk (`CustomWslDistroDir`) must be on a local drive. Pointing it at `Z:` fails with `Wsl/Service/RegisterDistro/MountDisk/HNS/E_ACCESSDENIED` and a restart loop (hit once, 2026-09-16).
- The VHDX is sparse and its size limit cannot be capped on the WSL2 backend. It grows and never shrinks on its own; `docker system prune` frees space inside it only. To give space back to `D:`: prune, quit Docker Desktop, `wsl --shutdown`, then compact the `.vhdx` under `D:\Vachuskuv_pruser\DockerDesktopWSL` from an admin `diskpart` (`select vdisk file=...`, `attach vdisk readonly`, `compact vdisk`, `detach vdisk`). On 2026-10-08 it had grown to ~110 GB, and a full `D:` turned it read-only mid-build and broke Docker's start. Budget ~40 GB; watch "Disk: X GB used" in the Docker status bar.
- The image and the repo hold no secrets. The running Training Container holds the Claude credential in the `rsna-claude-config` named volume (ADR-0007).

### Docker disk budget

| Component | Size |
|---|---|
| `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` (base, ADR-0006) | 4.43 GB compressed, 12.5 GB unpacked (`devel` tags are ~3.5× larger compressed: avoid) |
| Our layer (Jupyter, timm, OpenCV, DICOM decoders, Claude Code; no Node) | 2–3 GB |
| Writable layer, logs, BuildKit cache, WSL system distro | 3–7 GB |
| `vllm/vllm-openai:v0.11.0` (label image base, milestone 6) | 12.5 GB compressed (sum of its amd64 layers, 2026-10-05); unpacked not measured, expect roughly twice that |
| Working total / safe allocation | ~15–20 GB / ~40 GB without the label image; with it, likely past ~40 GB: check "Disk: X GB used" before `build label` |

## CUDA ceiling

Driver 573.24 rejects any container needing CUDA ≥ 12.9:

```
nvidia-container-cli: requirement error: unsatisfied condition: cuda>=12.9
```

Raising the driver needs admin. Most current Docker Hub images are CUDA 13.x and unusable here. **Pin every image to CUDA ≤ 12.8.** Confirmed working: `nvidia/cuda:12.6.3-base-ubuntu22.04` and a cu12.6 `pytorch/pytorch` runtime image. The Training Container's base is `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` (torch 2.10.0+cu128, matching the Kaggle Runtime, ADR-0006); `scripts/check_container.py` confirmed it on this driver on 2026-09-24 (four A5000s, with the NVML workaround in the Docker Desktop section). `pytorch/pytorch` images do not set `NVIDIA_REQUIRE_CUDA`, so a too-new one fails at CUDA initialisation, not at `docker run`: check `torch.cuda.is_available()`, not just `nvidia-smi`.

The host CUDA *toolkits* (v12.1, v12.8 under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\`) are irrelevant: containers ship their own runtime and need only the driver, injected by WSL from `/usr/lib/wsl/lib`. `nvidia-smi`'s header (driver + max supported CUDA) sets the ceiling; `nvcc --version` does not.

## Windows gotchas

- **260-char path limit**: `Study UID / Series UID / SOP UID.dcm` nesting is long. Keep roots short; enable long-path support if it bites.
- Symlinks need admin. Hardlinks work on both `D:` and `Z:`.
- Docker's WSL VM inherits no mapped drives and no user credentials.

## Cache sizing (820k Slices)

| Target | Format | Est. size |
|---|---|---|
| 224×224 | uint8 `.npy` | ~41 GB |
| **256×256** | **uint8 `.npy`** | **~54 GB (recommended start)** |
| 320×320 | uint8 `.npy` | ~84 GB |
| 384×384 | uint8 `.npy` | ~121 GB (tight) |
| 256×256 | JPEG q90 | ~15 GB |
