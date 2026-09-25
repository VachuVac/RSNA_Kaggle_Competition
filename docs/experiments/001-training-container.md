# 001 — Training Container check

**Date**: 2026-09-25  **Config**: none  **Commit**: `c27c2e7` (image definition the check ran on)

Not a model experiment: the measured state of the Training Container that closes milestone 2. The Results
section is the output of `scripts/check_container.py` (all five sections) inside the container, unedited
except that its headings are one level lower.
Rerun it after any image rebuild, Docker Desktop change or driver change, and add a dated note if a number moves.

## Hypothesis

The Kaggle-matching image (ADR-0006) runs on driver 573.24 with four GPUs, the non-root Container Agent can
write to the repo (ADR-0007), and the `D:` bind mount is fast enough to hold the Cache.

## Setup

Host, as set by the Host Agent (tickets 03, 04):

| item | value |
|---|---|
| Docker Desktop | 4.91.0 (239619), engine 29.8.0, WSL2 backend; auto-update off (`DisableUpdate: true`, `AutoDownloadUpdates: false`, `SilentModulesUpdate: false` in `settings-store.json`) |
| WSL2 (`%UserProfile%\.wslconfig`) | `[wsl2]` `swap=0`, `crashDumpFolder=D:\Vachuskuv_pruser\wsl-crashes`; `memory` unset (default, ~283 GB in the VM); to cap it if other users need RAM, add e.g. `memory=128GB` there and run `wsl --shutdown`. Before the change a container saw 72 GB of swap backed by a `swap.vhdx` on `C:`; after it, `Swap: 0` |
| NVIDIA driver | 573.24 (CUDA ≤ 12.8), 4× RTX A5000, WDDM |

Image `rsna-train:dev`, rebuilt from a clean state (`docker compose -f env/docker/compose.yaml build --no-cache --pull train`, image id `11c0034b2b6c`, 14.8 GB):

| item | value |
|---|---|
| base | `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b855663…bcca`: torch 2.10.0+cu128, cuDNN 9, NCCL 2.27.5, Python 3.12 |
| pip packages | `pip freeze` in the rebuilt image is identical to the committed `env/docker/requirements.lock.txt` |
| Claude Code | 2.1.281 (`CLAUDE_CODE_VERSION`, native installer), `DISABLE_AUTOUPDATER=1` |
| Container Agent permission mode | bypass (`claude --dangerously-skip-permissions`) as non-root `ubuntu` (UID 1000); the root + auto-mode fallback is not needed (Write access below) |
| mounts | the repo at `/workspace` only; named volumes `rsna-claude-config`, `rsna-shell-history` |

Command, from the repo root on the host:

    docker compose -f env/docker/compose.yaml run --rm -T train python scripts/check_container.py --out <file>

Exit code 0. On stderr: `NCCL completed only with NCCL_CUMEM_ENABLE=0; multi-GPU runs need it (NCCL section).`

## Results

### CUDA

| item | value |
|---|---|
| available | yes |
| torch | 2.10.0+cu128 |
| CUDA | 12.8 |
| device 0 | NVIDIA RTX A5000 |
| device 1 | NVIDIA RTX A5000 |
| device 2 | NVIDIA RTX A5000 |
| device 3 | NVIDIA RTX A5000 |

### Write access

| item | value |
|---|---|
| user | ubuntu (uid 1000) |
| directory | /workspace, owner 0:0, mode 0777 |
| create and delete a file | yes |
| new file | owner 1000:1000, mode 0644 |

### Read speed

| measurement | bind mount /workspace/cache | container /tmp |
|---|---|---|
| small files, 10 000 × 64 KiB, first read (Linux page cache dropped) | 275 files/s | 3 133 files/s |
| small files, second read | 255 files/s | 20 861 files/s |
| sequential, one 1 GiB file, first read (Linux page cache dropped) | 155 MB/s | 700 MB/s |
| sequential, second read | 134 MB/s | 6 305 MB/s |

### NCCL

| item | value |
|---|---|
| all-reduce, 4 ranks × 100 MiB | **no**: rank 0 exited 1: NCCL WARN Cuda failure 999 'unknown error' (include/alloc.h:237) |
| transport | none seen |
| bus bandwidth | not measured |
| pinned memory on every rank | yes |
| all-reduce, 4 ranks × 100 MiB, NCCL_P2P_DISABLE=1 | **no**: rank 0 exited 1: NCCL WARN Cuda failure 999 'unknown error' (include/alloc.h:237) |
| transport, NCCL_P2P_DISABLE=1 | none seen |
| bus bandwidth, NCCL_P2P_DISABLE=1 | not measured |
| pinned memory on every rank, NCCL_P2P_DISABLE=1 | yes |
| all-reduce, 4 ranks × 100 MiB, NCCL_CUMEM_ENABLE=0 | completed |
| transport, NCCL_CUMEM_ENABLE=0 | SHM/direct/direct |
| bus bandwidth, NCCL_CUMEM_ENABLE=0 | 4.0 GB/s |
| pinned memory on every rank, NCCL_CUMEM_ENABLE=0 | yes |
| workaround needed | **NCCL_CUMEM_ENABLE=0** |

### DICOM decode

| transfer syntax | Slice | shape | dtype | checksum |
|---|---|---|---|---|
| Explicit VR LE | test_series/1.2.826.0.1.3680043.8.498.10047035057544427318018579121635276191/1.2.826.0.1.3680043.8.498.11580656442259111255675562605155903947/1.2.826.0.1.3680043.8.498.10492923471392639089206565125595901837.dcm | 960 × 960 | uint16 | ded7dc7ca52d59dc |
| Implicit VR LE | reference/MR_small_implicit.dcm | 64 × 64 | int16 | 88617aaa46138fb1 |
| JPEG Lossless | reference/JPEG-LL.dcm | 1024 × 256 | int16 | a6e9d32143339d3f |
| JPEG 2000 | reference/MR_small_jp2klossless.dcm | 64 × 64 | int16 | 88617aaa46138fb1 |

### DICOM decode in the Prep Env

`python scripts/check_container.py --sections decode --profile windows` in the Prep Env, same day:

| transfer syntax | Slice | shape | dtype | checksum |
|---|---|---|---|---|
| Explicit VR LE | test_series/1.2.826.0.1.3680043.8.498.10047035057544427318018579121635276191/1.2.826.0.1.3680043.8.498.11580656442259111255675562605155903947/1.2.826.0.1.3680043.8.498.10492923471392639089206565125595901837.dcm | 960 × 960 | uint16 | ded7dc7ca52d59dc |
| Implicit VR LE | reference/MR_small_implicit.dcm | 64 × 64 | int16 | 88617aaa46138fb1 |
| JPEG Lossless | reference/JPEG-LL.dcm | 1024 × 256 | int16 | a6e9d32143339d3f |
| JPEG 2000 | reference/MR_small_jp2klossless.dcm | 64 × 64 | int16 | 88617aaa46138fb1 |

Byte-identical to the container's section above: same shapes, dtypes and checksums for all four transfer
syntaxes, so the Cache written by the Prep Env and decoding in the container see the same pixels. The Kaggle
Runtime needs the same check once the decoder wheels are uploaded.

## Conclusion

Milestone 2 is done. Keep the image as built; the settings the check forces:

- **Multi-GPU runs need `NCCL_CUMEM_ENABLE=0`**, set by the training launcher, never in the image. NCCL then runs
  over shared memory (no P2P under WSL2) at ~4 GB/s bus bandwidth on 100 MiB.
- **Cache layout (milestone 4): one file per Series, on the bind mount.** The bind mount reads ~250–275 small
  files/s and ~135–155 MB/s, and the Linux page cache does not help it (the second read is no faster), while the
  container's own filesystem is faster by 11× (small files) and 4.5× (sequential) cold, and 80× and 47× warm.
  - One file per Slice is out: 819 635 files at ~260/s is ~53 min of opens per epoch.
  - One file per Series (~24 400 files, ~2.2 MB each at 256×256 uint8) costs ~1.5 min of opens and ~6 min of
    bandwidth for the ~54 GB Cache per full epoch: bandwidth-bound, so shards would save at most the ~1.5 min and
    are not worth their complexity.
  - Still open, for milestone 5 to decide on measured epoch times: if ~6 min of I/O per full epoch turns out to
    matter against GPU time, copy the Cache into a `rsna-` named volume as a rebuildable copy (the master stays on
    `D:`, hard rule 3). That goes beyond ADR-0007's "tool state" volumes, so it needs an amendment to that ADR first. Parallel readers (DataLoader workers) on the bind mount are not measured; they may raise
    the numbers above.
