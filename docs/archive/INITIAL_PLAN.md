# RSNA Knee Abnormality Detection — Initial Plan

**Created:** 2026-09-16
**Status:** Environment design settled. Nothing built yet. Download not started.
**Deadline:** ~1 month from creation date (competition showed "A MONTH TO GO" on 2026-09-16)

---

## 0. Where Things Live

This project deliberately spans **two roots**. Getting these mixed up is the easiest mistake to make here, so it is the first thing in this document.

| What | Where | Why there |
|---|---|---|
| **Working root** — code, notebooks, this plan, Dockerfile, scripts, checkpoints, submissions | **`D:\Vachuskuv_pruser\RSNA`** | Local disk. Fast, and Docker can bind-mount it. |
| **Raw dataset — 569.76 GB** | **`Z:\Student\2025_Vachuska\RSNA\data`** | Only 211 GB free on `D:`. The share has ~25 TB. This is the **single copy**. |
| Preprocessed cache (~54–84 GB) | `D:\Vachuskuv_pruser\RSNA\cache` | Read every epoch — must be local. |
| Docker virtual disk (~40 GB) | `D:\Vachuskuv_pruser\DockerDesktopWSL` | WSL2 cannot mount a VHDX from a network share. |

**The raw data must be downloaded to `Z:\Student\2025_Vachuska\RSNA\data`.** It does not fit on `D:` and must never be copied there. Only the much smaller preprocessed cache lives locally.

---

## 1. The Competition

**RSNA Knee Abnormality Detection** — Radiological Society of North America
`https://www.kaggle.com/competitions/rsna-knee-abnormality-detection`
Type: **Research Code Competition** (check Rules tab for submission constraints)

### Task

Predict **per-study probability of 12 binary findings** from multimodal knee MRI.

| Label | Meaning |
|---|---|
| `ACL` | Anterior cruciate ligament injury |
| `MCL` | Medial collateral ligament injury |
| `Medial Meniscus` | Medial meniscus tear |
| `Lateral Meniscus` | Lateral meniscus tear |
| `Medial OA` | Osteoarthritis, medial tibiofemoral compartment |
| `Lateral OA` | Osteoarthritis, lateral tibiofemoral compartment |
| `PF OA` | Patellofemoral osteoarthritis |
| `Effusion` | Joint effusion / excess fluid |
| `Synovitis` | Inflammation of the joint lining |
| `Baker's` | Baker's cyst |
| `Contusion` | Bone contusion / bone bruise |
| `Fracture` | Fracture |

### Data

| | |
|---|---|
| Total size | **569.76 GB** |
| File count | **819,640 files** |
| Types | `.dcm`, `.csv` |
| Modality | Knee MRI, one `.dcm` per slice |
| Layout | `train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm` |
| Series length | 20–45 slices typical (median 30), long tail to a few hundred |
| Test set | ~1300 studies |

**Derived estimates** (confirm against `train.csv` once downloaded):

- 569.76 GB / 819,640 files ≈ **695 KB/slice** → consistent with ~512×512 16-bit MRI
- ~820k slices / ~30 per series ≈ **~27,000 series**
- At a few series per study ≈ **~6,000–7,000 studies**

### Files

- **`train.csv`** — one row per training study: `StudyInstanceUID`, `Report` (free-text radiology report, **may be in any of several languages**), plus the 12 binary labels
- **`train_series.csv`** — one row per series: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive` (0/1), `Fat_Suppression` (0/1), `Anatomical_Plane` (Sagittal / Coronal / Axial)
- **`train_series/`** — the training DICOMs
- **`test.csv`** / **`test_series.csv`** / **`test_series/`** — example test data, replaced with real test data at scoring time
- **`sample_submission.csv`** — all label columns set to 0.5

### Modelling notes flagged from the data description

- **Only a small subset of training studies carry per-condition labels.** Free-text radiology reports are provided for the rest, and deriving labels from those reports is likely central to competing well.
- **`Report` is NOT provided at test time.** Any report-based approach must be training-time only (e.g. pseudo-labelling), never an inference input.
- Reports are **multilingual** — plan for that if doing NLP label extraction.
- **DICOM notes:** intensities, orientations and resolutions vary across series and studies. Transfer syntaxes are a mix of *uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, Implicit VR Little Endian*. Every DICOM has been stripped to an allowlisted set of 86 metadata tags.
- **Distribution notice:** abnormality prevalence is **not guaranteed** to match across train / public LB / final evaluation sets. Do not over-tune to the public leaderboard.

---

## 2. The Machine

| | |
|---|---|
| OS | Windows Server 2022 Standard (10.0.20348) |
| Hardware | Supermicro AS-4124GS-TNR, physical (not a VM) |
| CPU | 2× AMD EPYC 7F52 16-Core — **32 cores / 64 threads** |
| RAM | **~576 GB** |
| GPU | **4× NVIDIA RTX A5000, 24 GB each** |
| NVIDIA driver | 573.24, **WDDM** driver model (not TCC) |
| User | `ms\vachuvac` — **not an administrator** |

### Drives

| Drive | Type | Free (2026-09-16) | Usable? |
|---|---|---|---|
| `C:` | Local, system | ~19 GB | Avoid — system drive, nearly full |
| `D:` | Local | **211 GB** | ✅ **Working root: `D:\Vachuskuv_pruser`** |
| `E:` | Local | ~20 GB | Too small |
| `F:` | Local | ~128 GB | ❌ **OFF-LIMITS** — belongs to someone else (spoken rule, not a permissions one) |
| `Z:` | **SMB network share** `\\147.32.72.106\16122` | ~25 TB | ✅ **Raw dataset only** |

---

## 3. Measured Performance

Benchmarked on this machine 2026-09-16 — these are measurements, not estimates.

| Operation | `Z:` (SMB) | `C:` (local) | Penalty |
|---|---|---|---|
| Sequential read | 104 MB/s | 1648 MB/s | **16×** |
| Sequential write | 85 MB/s | 274 MB/s | 3× |
| Create small files | 140/s | 2026/s | **14×** |
| `stat()` a file | 305/s | 22100/s | **72×** |
| Open + read small file | 71/s | 905/s | **13×** |
| Hardlinks | YES | YES | — |
| Symlinks | No (needs admin) | No | — |

**Interpretation:** ~104 MB/s sequential read ≈ a saturated **1 Gbps** link. Bandwidth is acceptable; **latency is the problem**. The 72× `stat()` penalty is what hurts, and no amount of fiber fixes latency — only fewer round-trips does. Workloads that touch many small files (conda environments, per-slice DICOM reads) are latency-bound, not bandwidth-bound.

---

## 4. Decision Log

Decisions and the reasoning behind them, recorded so they do not get re-litigated.

### Docker Desktop on Windows Server — works, with caveats

Docker Desktop is officially unsupported on Windows Server SKUs, but it **is installed and running** here (v4.91.0, engine 29.8.0, per-user install under `%LOCALAPPDATA%`, WSL2 backend). Linux containers, 64 CPUs, ~283 GB RAM visible to the VM.

### GPU passthrough — confirmed working

The `docker-desktop` WSL distro has `/dev/dxg` and the full WSL CUDA driver stack (`libcuda.so`, `libnvidia-ml.so.1`, `nvidia-smi`) in `/usr/lib/wsl/lib`. GPUs are **WDDM**, not TCC — TCC-mode GPUs are invisible to WSL2 and would have been a dead end.

### Docker's virtual disk must live on a LOCAL drive

Setting the disk image location to `Z:` **fails hard**:

```
Wsl/Service/RegisterDistro/MountDisk/HNS/E_ACCESSDENIED
```

WSL2 memory-maps the VHDX and needs block-level access that SMB cannot provide. The files *copy* to `Z:` fine, then fail at mount — producing a restart loop. **This is not fixable.** Disk image now lives at `D:\Vachuskuv_pruser\DockerDesktopWSL` (resolved 2026-09-16).

### Docker cannot see `Z:`

The WSL VM mounts only `/mnt/host/c`, `/d`, `/e`, `/f`. `Z:` is a **mapped network drive** (DriveType=4), and mapped drives are per-user Windows sessions the WSL VM never inherits. A bind-mount of a `Z:` path **silently mounts an empty directory** — the worst failure mode, with no error.

This is the single reason the project spans two roots: the container can reach `D:` but never `Z:`.

### Rejected: CIFS mount inside the container

Would work, but requires storing the **domain password** (`ms\vachuvac`) in plaintext for the mount. Rejected — the architecture in §5 avoids credentials entirely.

### Rejected: Kerberos CIFS (`sec=krb5`)

The "proper" credential-free mount, but needs a domain-joined Linux system and a keytab. Too much setup, likely needs IT involvement.

### Rejected: WSL `drvfs` UNC mount

Genuinely credential-free (reuses the authenticated Windows session), but only works inside a normal WSL distro. Docker Desktop's daemon runs in its own VM and will not reliably bind-mount such a path.

### Rejected: conda-only on Windows as the training environment

This was the fallback when no local disk was available. Now rejected for training because:

- **NCCL does not exist on Windows.** PyTorch distributed on Windows supports only the **Gloo** backend, which is substantially slower for GPU collectives. This effectively caps training at **one GPU per run** — wasting 3 of the 4 A5000s.
- `torch.compile` depends on Triton, whose Windows support is still explicitly a work in progress (community fork archived Feb 2026; official production-readiness still an open issue as of Mar 2026). Mature on Linux for years.
- flash-attention, xformers and DeepSpeed are Linux-first or Linux-only.

A **small** Windows conda env is still used for data prep (§5) — just not for training.

### Rejected: two copies of the dataset

570 GB will not fit on `D:` (211 GB) alongside anything else. The raw archive lives on `Z:` and nowhere else.

---

## 5. Final Architecture

```
  Kaggle
    │  download (Windows conda env, native Z: access, no credentials)
    ▼
  Z:\Student\2025_Vachuska\RSNA\data\          <- 569.76 GB raw DICOM, SINGLE COPY
    │
    │  ONE-TIME preprocessing pass
    │  (Windows conda env: pydicom + pylibjpeg, parallel across 64 threads)
    │  decode -> resize -> uint8
    ▼
  D:\Vachuskuv_pruser\RSNA\cache\              <- ~54-84 GB preprocessed, LOCAL
    │
    │  bind mount (local path — no credentials, no network)
    ▼
  Container: PyTorch 2.14 + CUDA 12.6, 4x A5000, NCCL, torch.compile
```

**Why this works:** Windows is already authenticated to the share, so it does all `Z:` access. The container only ever touches local disk. No password is stored anywhere, the 570 GB is never duplicated, and training reads at local-disk speed instead of paying SMB latency on every batch.

### Two environments

**1. Windows conda env** (`D:`, ~2 GB) — data prep only
`kagglehub`, `pydicom`, `pylibjpeg`, `pylibjpeg-libjpeg`, `pylibjpeg-openjpeg`, `numpy`, `pillow`, `pandas`
Handles: download → `Z:`, and the one-time preprocessing pass → `D:`
This env is the **only** thing that touches `Z:`.

**2. Docker container** (`D:`, ~40 GB) — all training
Base: `pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime` (~9–10 GB on disk; the `devel` tag is ~30 GB — avoid)
Plus: JupyterLab, MONAI, timm, albumentations, OpenCV headless, scikit-learn
Mounts: `D:\Vachuskuv_pruser\RSNA` only. Never `Z:`.

### Docker disk budget

| Component | Size |
|---|---|
| PyTorch + CUDA base (uncompressed) | 9–10 GB |
| Our layer (Jupyter, MONAI, timm, pydicom, OpenCV) | 2–3 GB |
| Container writable layer + logs | 0.5–1 GB |
| BuildKit cache | 2–5 GB |
| WSL system distro | ~0.5 GB |
| **Working total** | **~15–20 GB** |
| **Safe allocation (VHDX never shrinks)** | **~40 GB** |

**The virtual disk limit cannot be capped on the WSL 2 backend** — that slider only exists on the Hyper-V backend. Docker Desktop states this in Settings → Resources → Advanced: *"You are using the WSL 2 backend, so resource limits are managed by Windows."*

This is fine, because **the VHDX is sparse**: the reported `limit 1006.85 GB` is a theoretical maximum, not reserved space. The file only occupies what is actually in it (2.34 GB as of 2026-09-16). Protection is therefore operational, not configured:

- Watch the `Disk: X GB used` figure in the Docker Desktop status bar
- Run `docker system prune` periodically
- Expect ~15–20 GB steady state against 264 GB free on `D:`

### Preprocessed cache sizing (820k slices)

| Target | Format | Est. size | Fits `D:`? |
|---|---|---|---|
| 224×224 | uint8 `.npy` | ~41 GB | ✅ |
| **256×256** | **uint8 `.npy`** | **~54 GB** | ✅ recommended start |
| 320×320 | uint8 `.npy` | ~84 GB | ✅ |
| 384×384 | uint8 `.npy` | ~121 GB | ✅ tight |
| 256×256 | JPEG q90 | ~15 GB | ✅ |

---

## 6. CRITICAL RULES

Violating any of these costs hours or breaks the machine. Read before running anything.

### 🔴 Raw data goes to `Z:`, never to `D:`

**Download target: `Z:\Student\2025_Vachuska\RSNA\data`**
569.76 GB will not fit on `D:` (211 GB free). There is exactly one copy of the raw dataset and it lives on the share. Only the preprocessed cache is local.

### 🔴 `KAGGLEHUB_CACHE` must point at `Z:` before any download

`kagglehub` defaults its cache to `~/.cache/kagglehub` — on **`C:`, ~19 GB free**. A 570 GB download there fills the Windows system drive and hard-fails, potentially taking Windows with it.

```
set KAGGLEHUB_CACHE=Z:\Student\2025_Vachuska\RSNA\data\.kagglehub
```

Set this **first, every time**, before any download command.

### 🔴 NEVER walk the dataset directory tree

819,640 files at **305 `stat()`/s** over SMB ≈ **45 minutes just to list them**.

- ❌ `glob.glob("train_series/**/*.dcm")`
- ❌ `os.walk(...)`
- ❌ `Path.rglob(...)`
- ✅ Build every path deterministically from **`train_series.csv`**, which gives `StudyInstanceUID` and `SeriesInstanceUID`.
- ✅ If a full file index is genuinely needed, build it **once** and cache it as parquet on `D:`.

### 🔴 Docker's disk image must never point at `Z:`

Causes `E_ACCESSDENIED` and an unrecoverable restart loop. Local drives only. (Already hit once — see §4.)

### 🔴 A bind-mount from `Z:` fails SILENTLY

It mounts an empty directory rather than erroring. If a container sees no data, check this before debugging anything else. The container should never be given a `Z:` path at all.

### 🔴 CUDA 12.8 is the ceiling — CUDA 13.x images will NOT run

Verified 2026-09-16. Driver **573.24** rejects any container requiring CUDA ≥ 12.9:

```
nvidia-container-cli: requirement error: unsatisfied condition: cuda>=12.9,
please update your driver to a newer version, or use an earlier cuda container
```

Raising the driver needs **admin**, which we do not have. Most current images on Docker Hub are now CUDA 13.x and are unusable here. **Pin every image to CUDA ≤ 12.8.** `nvidia/cuda:12.6.3-base-ubuntu22.04` and `pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime` are confirmed working.

**The installed CUDA toolkit is irrelevant to this.** Two different numbers get called "CUDA version":

| Command | Reports | Sets the container ceiling? |
|---|---|---|
| `nvidia-smi` header | Driver version + **highest CUDA the driver supports** | ✅ **Yes** |
| `nvcc --version` | Installed CUDA **toolkit** | ❌ No |

This machine has toolkits v12.1 and v12.8 under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\`, with `CUDA_PATH` on v12.8. None of that matters: a CUDA container ships its own complete CUDA runtime and needs only the *driver*, injected by WSL via `/usr/lib/wsl/lib`. Installing a newer toolkit will never raise the ceiling — only a newer driver does.

**Not a practical limitation.** CUDA 12.8 is current, PyTorch 2.14 ships CUDA 12.6 builds, and all 4 GPUs are confirmed working. A wrong image tag fails instantly and cheaply at `docker run`, not mysteriously during training.

### 🟠 Decode DICOM once, never per epoch

JPEG 2000 / JPEG Lossless decode is expensive and the data is on a network share. One preprocessing pass → `D:` cache → every epoch reads local uint8 arrays. Re-decoding per epoch would leave 4 A5000s idle waiting on the network.

### 🟠 The VHDX grows and never shrinks

`docker system prune` frees space *inside* the virtual disk; the file on disk stays large. Reclaiming it needs a manual compact. Budget headroom (hence 40 GB safe vs 15 GB minimum) and prune regularly.

### 🟠 Watch the Windows 260-character path limit

Deep nesting (`Study UID / Series UID / SOP UID.dcm` — all long UIDs) plus a long root can exceed `MAX_PATH`. Keep root paths short. Enable long-path support if it becomes a problem.

### 🟠 `F:` is off-limits

Technically writable, but belongs to someone else by spoken agreement. Do not use it.

### 🟠 Checkpoint every epoch

Cheap insurance on multi-hour runs.

---

## 7. Current State

- ✅ Docker Desktop 4.91.0 installed, per-user, WSL2 backend, engine 29.8.0
- ✅ **Docker WORKING** — `CustomWslDistroDir` = `D:\Vachuskuv_pruser\DockerDesktopWSL`, VHDX files relocated, `docker-desktop` distro running. Engine reports 64 CPUs, ~283 GB RAM.
- ✅ **GPU verified inside a container** — `docker run --gpus all nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi` lists all **4× RTX A5000**. Full stack confirmed end to end.
- ✅ CUDA ceiling established: **≤ 12.8** (see §6)
- ✅ **`Z:` cleaned** — stale `Z:\Student\2025_Vachuska\DockerDesktopWSL\` deleted 2026-09-16.
- ✅ Host CUDA confirmed: driver 573.24 → **CUDA 12.8 ceiling**; toolkits v12.1 and v12.8 installed on Windows (toolkits are irrelevant to containers — see §6).
- ℹ️ Virtual disk limit is **not cappable** on the WSL 2 backend, and does not need to be — the VHDX is sparse. Prune periodically instead (see §5).
- ❌ No Kaggle API token on this account (`~/.kaggle/kaggle.json` absent)
- ❌ Competition rules not confirmed accepted — **download 403s without this**
- ❌ Nothing downloaded, no environments built

---

## 8. Next Steps

1. ~~**Repair Docker**~~ — ✅ done 2026-09-16. Disk image at `D:\Vachuskuv_pruser\DockerDesktopWSL`, GPU verified in-container.
2. ~~**Clean `Z:` / cap disk**~~ — ✅ done 2026-09-16. `Z:` leftovers deleted; disk cap is not applicable on WSL 2 (see §5).
3. **Build the Windows conda env** on `D:` for data prep
4. **Get Kaggle API token** and accept competition rules on the site
5. **Start the download** into `Z:\Student\2025_Vachuska\RSNA\data` — 570 GB, resumable, `KAGGLEHUB_CACHE` on `Z:`. **This is the critical path; start it as early as possible.** At 100 Mbps ≈ 13 hours; at 1 Gbps ≈ 1.5 hours.
6. **Verify the download** by file count (expect 819,640) — do not trust a silent success
7. **Build the Dockerfile and compose** (can run in parallel with the download)
8. **Preprocessing pass** once the download completes — ~2–4 hours, parallelised across 64 threads, writing to `D:\Vachuskuv_pruser\RSNA\cache`
9. **Then** talk about modelling

---

## 9. Open Questions

- Does `kagglehub` resume a partial 570 GB download cleanly, or is the Kaggle CLI safer here? Worth testing on a small competition first.
- Does `kagglehub` need ~2× space transiently (zip + extracted)? `Z:` has 25 TB so it is unlikely to bite, but worth knowing.
- What are the **Research Code Competition** submission constraints? Read the Rules tab — these often restrict runtime and internet access, and require notebook-based submission.
- What is the actual study count and label coverage? Confirm from `train.csv` once downloaded.
- How many studies carry real labels versus report-only? This determines how much the NLP label-extraction path matters.

---

## Appendix: Useful Paths

```
WORKING ROOT (code, notebooks, this file)
                      D:\Vachuskuv_pruser\RSNA
Preprocessed cache    D:\Vachuskuv_pruser\RSNA\cache
Docker disk image     D:\Vachuskuv_pruser\DockerDesktopWSL

RAW DATA (569.76 GB, single copy — NEVER copy to D:)
                      Z:\Student\2025_Vachuska\RSNA\data
kagglehub cache       Z:\Student\2025_Vachuska\RSNA\data\.kagglehub

Docker CLI            C:\Users\vachuvac\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe
Docker settings       C:\Users\vachuvac\AppData\Roaming\Docker\settings-store.json
Stale VHDX (rm)       Z:\Student\2025_Vachuska\DockerDesktopWSL\main\ext4.vhdx
```
