# Plan

Living document: current state, what is next, what is unknown. Update when state changes; history is in git.

**Deadline**: final submission 2026-10-22 23:59 UTC (~5 weeks from 2026-09-16). Rules must be accepted on Kaggle by 2026-10-15.

## State (2026-09-24)

Done:
- Docker Desktop working with WSL2 backend, VHDX on `D:`, GPU verified in-container (4× A5000).
- CUDA ceiling established (≤ 12.8). Base images confirmed.
- `Z:` cleaned of stale Docker files.
- Repo structure created; competition docs captured under `docs/competition/`. Conventions researched in `docs/research/agentic-repo-structure.md`.
- Prep Env built at `D:\Vachuskuv_pruser\envs\rsna-prep` by `env/windows-prep/create.ps1` (re-runnable; loose `environment.yml`, frozen `requirements.lock.txt`). `pre-commit` hooks installed, revisions pinned.
- Download tooling: `scripts/download.ps1 [-DryRun]` sets `KAGGLEHUB_CACHE` from `configs/paths.yaml`, runs `scripts/download.py` in the Prep Env and appends to `logs/download.log`. The guard (`rsna.preprocess.download.resolve_kagglehub_cache`) refuses anything not on `Z:`. `Z:\Student\2025_Vachuska\RSNA\data` created. Dry run reaches Kaggle and gets 403 until the token exists and rules are accepted.
- Download runbook and finalisation: `docs/experiments/000-data-audit.md` has the exact commands (dry run, 3-minute interruption test, full run) and the outcome table. `scripts/download_finalize.py` renames the extracted tree to `windows.raw`, copies the five CSVs to `windows.tables` and proves `train.csv` opens from there. `scripts/download.py` refuses a full run once `windows.raw` exists (kagglehub would re-fetch 570 GB).
- kagglehub 1.0.2 mechanics (from its source): one `.archive` zip then `zipfile` extraction, ~2× 570 GB transient on `Z:`. Interruption test 2026-09-16: kagglehub **resumes** (Range request from the partial archive). Archive is 247 GB compressed, ~38 MB/s.
- `rsna.config.load_paths()` (profile from argument or `RSNA_ENV`; `container.raw` is `None`) and `rsna.data.raw` (Series/Slice paths from identifiers, Slice listing via manifest). `configs/paths.yaml` now has `tables` in every profile and `windows.raw` points at the post-download `data/raw` layout.
- Manifest builder and verifier (`rsna.preprocess.manifest`, `scripts/build_manifest.py`): one `os.scandir` walk of `windows.raw` → `cache/manifest.parquet` (split, Study, Series, SOP, relpath, size); report vs `train_series.csv` + `test_series.csv` (`rsna.data.tables.load_series_table`) with missing/extra Series, Studies with no Series, Slices-per-Series summary; exit 1 on a missing Series.
- **Milestone 1 done (2026-09-17).** Download 1 h 55 min + extraction 5 h 13 min; `download_finalize.py` put the Raw Data at `windows.raw` and the CSVs in `cache/tables`. The one walk took 17.5 min: 819 635 Slices (Kaggle's 819 640 counts the five CSVs), zero missing or extra Series. `cache/manifest.parquet` (64 MB) is now the only source of Slice paths.
- **Milestone 3 done.** `scripts/audit_data.py` (`rsna.data.audit`) wrote the audit into `docs/experiments/000-data-audit.md` and the measured numbers replaced the README estimates. Headline: 4 407 train Studies, **only 58 Labelled**; 24 371 Series, median 5 per Study; nine Report languages (`rsna.preprocess.reports.detect_language`); Slices per Series median 30 / p95 45 / max 320; 695 KB per Slice, 569.2 GB. Test split on disk is a 3-Study placeholder.

Not done:
- Training Container: tracer bullet built 2026-09-24 (`rsna-train:dev`, 14 GB; start command in `env/docker/README.md`). `scripts/check_container.py` in it: torch 2.10.0+cu128 sees four A5000s; `ubuntu` can create and delete files in `/workspace` (directory root-owned 0777, new files 1000:1000 0644), so bypass mode as `ubuntu` stands and the root fallback is not needed. Every installed package that the Kaggle Runtime also has is at Kaggle's version. Four-GPU `cuInit` crashes without NVML first; worked around in the image (`docs/environment.md`). Read speed measured 2026-09-24, single-threaded: the `/workspace` bind mount reads ~250 small (64 KiB) files/s and 160 MB/s sequential, and a second read is no faster (the bind mount gets no Linux page cache); the container's own filesystem reads 2 766 → 25 106 files/s and 1.1 → 9.4 GB/s. So one file per Slice (~55 min per epoch at 250/s) is out; one file per Series (~2 MB each) is bandwidth-bound, so shards would save at most ~25%. Open decision for milestone 4: a full Cache pass over the bind mount costs ~5.5 min per epoch at 160 MB/s whatever the layout, versus page-cache speed if the Cache lives on the container's filesystem (a named volume, out of scope for milestone 2). Parallel readers are not measured. Container Agent built 2026-09-24: Claude Code 2.1.281 pinned, updater off, config and shell history in the `rsna-claude-config` / `rsna-shell-history` volumes (persist across `run --rm`); git in the container commits (as `Vachuska (Container Agent)`, pre-commit hooks baked into the image), sees no spurious changes, and cannot push; the ruff post-edit hook runs. The container uses its own LF git hook (`core.hooksPath`), because `.git/hooks/` holds a Windows-only script. `/login` done once; the login and `--continue` survive `docker compose down`. First commit by the Container Agent: bab933b. JupyterLab 4.5.11 built 2026-09-24 (`up jupyter`, profile `jupyter`, `127.0.0.1:8888` with token; verified 403 without the token and unreachable on the LAN address), and notebooks run headless with `jupyter nbconvert --execute` at Kaggle's nbclient 0.5.13 / ipykernel 6.17.1 (`env/docker/README.md`). NCCL measured 2026-09-24 (`scripts/check_container.py`, NCCL section): the plain four-rank all-reduce and the retry with `NCCL_P2P_DISABLE=1` both fail at init (`Cuda failure 999` in NCCL's cuMem allocator); with `NCCL_CUMEM_ENABLE=0` it completes over shared memory (`SHM/direct/direct`; no P2P under WSL2) at ~4 GB/s bus bandwidth on 100 MiB, and pinned memory works on all four ranks. Multi-GPU runs need `NCCL_CUMEM_ENABLE=0`, set by the training launcher, never in the image (`docs/environment.md`). DICOM decoders built 2026-09-24: pylibjpeg 2.1.0, -libjpeg 2.4.0, -openjpeg 2.6.0 in the image and the Prep Env (contract test keeps them equal), each needing a Kaggle wheel upload for the Submission. `rsna.data.raw.decode_slice` forces pylibjpeg. The download is all Explicit VR LE (every Series probed), so the Raw Data sample (`scripts/copy_raw_sample.py`: test placeholder + 2 smallest Labelled train Studies, 848 files, 0.651 GB) adds pydicom reference files for Implicit VR LE, JPEG Lossless and JPEG 2000; the check's decode section gives identical shapes, dtypes and checksums in the container and the Prep Env. Decisions: ADR-0006, ADR-0007; research in `docs/research/training-container.md`.
- Preprocessing Pass not started (milestone 4, now unblocked).
- Derived Labels: with 58 Labelled Studies they are the main training signal, not an extension; milestone 6 needs to move ahead of or alongside the baseline.

## Milestones

1. **Unblock the download**: done 2026-09-17. Runbook and measured outcome in `docs/experiments/000-data-audit.md`.
2. **Training Container**: `env/docker/Dockerfile` + `compose.yaml`, mount `D:\Vachuskuv_pruser\RSNA` at `/workspace` only, all four GPUs.
   - Base `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` pinned by digest: torch 2.10 cu128, matching the Kaggle Runtime (ADR-0006). Shared libraries pinned to `env/docker/kaggle-runtime.txt`.
   - Hosts the **Container Agent**: Claude Code from the native installer (no Node), non-root user `ubuntu`, bypass mode, login in the `rsna-claude-config` volume (ADR-0007). All training and inference work is driven from inside the container; the Host Agent handles the Windows side (`Z:`, download, Preprocessing Pass, WSL settings) and is the only one that pushes. The image and the repo hold no secrets; the running container holds the Claude credential. It cannot reach `Z:` or the user profile, so its blast radius is the repo directory.
   - Fallbacks: root + auto mode if `ubuntu` cannot write to the bind mount; the Host Agent with the container as a plain runtime if the Container Agent misbehaves on this Docker Desktop.
   - The Submission notebook is created with its Kaggle Runtime pinned to the original version ("Pin to original environment"), so a Kaggle Runtime update cannot change torch under a finished model, and always runs with internet off.
3. **Data audit**: done 2026-09-17, `scripts/audit_data.py` → `docs/experiments/000-data-audit.md`.
4. **Preprocessing Pass** (unblocked): decode → resize (start 256×256) → uint8 → `cache/`, parallel over 64 threads. Slice paths come from `cache/manifest.parquet`; nothing walks `Z:` again. 819 635 Slices at 695 KB mean; keep every Slice (Axial p95 is 144) and let the sampler subsample. ~2–4 h.
5. **Baseline**: per-Series 2.5D/3D encoder → Study-level aggregation → 12 sigmoids; CV split by Study; macro AUC. Submission notebook that runs offline in < 9 h.
6. **Derived Labels** from Reports (multilingual: en/es/tr/hr/el/de/bg/nl/fr) are the main training signal, since only 58 Studies are Labelled. Validate the rules and the model on the 58 Labelled Studies; treat them as a held-out set, not as training data, until the rules are trusted.
7. **Iterate**: architecture, resolution, Series selection by plane/contrast, ensembling. Keep the efficiency track in mind.
8. **Final week**: freeze, select 2 submissions, package weights as a Kaggle dataset.

## Tooling to add once code exists

- `.claude/skills/`: `run-experiment` (config → container run → `docs/experiments/` note) and `smoke-test` (tiny subset end-to-end before any long run), once their scripts exist. `validate-submission` is done.
- A `PreToolUse` hook that tails training-script output so logs stay out of context.

## Open questions

- Answered 2026-09-17: 4 407 Studies, 58 Labelled. The Derived Label path is the model's training signal, not an extension.
- How to derive labels across nine languages: per-language keyword rules, a translation step in the Prep Env, or a multilingual model; and how to measure them on 58 Labelled Studies without overfitting the rules to them.
- What does a 9 h offline notebook budget allow for ~1300 Studies × several Series? Sets the inference cost ceiling per Study.
- Which Series (plane × contrast) carry which Findings? Drives Series selection and per-Finding heads.
