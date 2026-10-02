# Plan

Living document: current state, what is next, what is unknown. Update when state changes; history is in git.

**Deadline**: final submission 2026-10-22 23:59 UTC (~5 weeks from 2026-09-16). Rules must be accepted on Kaggle by 2026-10-15.

## State (2026-10-02)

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
- **Milestone 2 done (2026-09-25).** Measured record: `docs/experiments/001-training-container.md` (clean rebuild, all five check sections, host settings); how-to in `env/docker/README.md`; decisions ADR-0006, ADR-0007. Carry forward: multi-GPU runs need `NCCL_CUMEM_ENABLE=0` from the training launcher (`docs/environment.md`); the DICOM decoders need Kaggle wheel uploads; the Container Agent commits and only the Host Agent pushes.
- **Milestone 4 done (2026-10-01).** Cache v1 `cache/s256-mmpad-p005-995/` (ADR-0008): every one of the 24 386 Series (train + test placeholder) `ok`, 819 633 of 819 635 Slices kept (2 `decode_error`: half the declared pixel bytes), all ordered by `ImagePositionPatient`, no off-plane, duplicate or odd-geometry Slices, 53.8 GB. Built in 1 h 41 min at 94 MB/s (8 workers × 8 threads, chosen by a pilot); verifier OK. Record and runbook: `docs/experiments/002-preprocessing-pass.md`. The Prep Env and the Training Container produce identical arrays (cross-environment hash check, 25 Series). Spot-check by eye OK (note 002). The 2 `decode_error` Slices are 8-bit pixel data under a 16-bit header; accepted as lost (ticket 12). Carry forward to milestone 5: the transform skips such Slices at test time too, so the Submission must write a row for every test Study even when a Series, or every Series of a Study, comes out `empty` (fallback such as the training prevalence per Finding); check whether the 2 affected Studies are among the 58 Labelled.

Not done:
- Derived Labels: with 58 Labelled Studies they are the main training signal, not an extension; milestone 6 needs to move ahead of or alongside the baseline.

## Next steps (2026-10-02)

Working mode from now on: the **Container Agent** is the default agent (training, inference, code, tests, docs, commits). The **Host Agent** is used only for what the container cannot reach: running anything on `Z:` or in the Prep Env, WSL and Docker Desktop settings, and `git push`.

1. **Research**:
   - **Models**: done 2026-10-02. `docs/research/models.md` (encoders, aggregation, libraries, inference budget; baseline in §8), `docs/research/backbones.md` and `docs/research/backbone-starting-point.md` (Slice encoder; the latter supersedes the former where they disagree), `docs/research/nv-reason-ct.md` (not useful). Baseline encoder `convnext_tiny.in12k_ft_in1k` under `torch.compile`; milestone-5 A/B against ConvNeXt V2-T and DINOv3 ConvNeXt-T. Inference on the T4 must use fp16 (bf16 is emulated, ~50× slower). `torch.compile` of DINOv3 ViTs needs `g++` in the image (only `gcc` today).
   - **Derived Labels**: how to derive labels from Reports in nine languages, and how to validate them on 58 Labelled Studies without overfitting (milestone 6, open question below).
2. Then milestone 5 (baseline, on Cache v1 `s256-mmpad-p005-995`) and milestone 6 (Derived Labels), alongside each other.

## Milestones

1. **Unblock the download**: done 2026-09-17. Runbook and measured outcome in `docs/experiments/000-data-audit.md`.
2. **Training Container**: done 2026-09-25, `docs/experiments/001-training-container.md`. `env/docker/Dockerfile` + `compose.yaml`, mount `D:\Vachuskuv_pruser\RSNA` at `/workspace` only, all four GPUs.
   - Base `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` pinned by digest: torch 2.10 cu128, matching the Kaggle Runtime (ADR-0006). Shared libraries pinned to `env/docker/kaggle-runtime.txt`.
   - Hosts the **Container Agent**: Claude Code from the native installer (no Node), non-root user `ubuntu`, bypass mode, login in the `rsna-claude-config` volume (ADR-0007). All training and inference work is driven from inside the container; the Host Agent handles the Windows side (`Z:`, download, Preprocessing Pass, WSL settings) and is the only one that pushes. The image and the repo hold no secrets; the running container holds the Claude credential. It cannot reach `Z:` or the user profile, so its blast radius is the repo directory.
   - Fallbacks: root + auto mode if `ubuntu` cannot write to the bind mount (not needed: `ubuntu` can write, note 001); the Host Agent with the container as a plain runtime if the Container Agent misbehaves on this Docker Desktop.
   - The Submission notebook is created with its Kaggle Runtime pinned to the original version ("Pin to original environment"), so a Kaggle Runtime update cannot change torch under a finished model, and always runs with internet off.
3. **Data audit**: done 2026-09-17, `scripts/audit_data.py` → `docs/experiments/000-data-audit.md`.
4. **Preprocessing Pass**: done 2026-10-01, `docs/experiments/002-preprocessing-pass.md`; Cache v1 is `cache/s256-mmpad-p005-995/` (53.8 GB, 1 h 41 min). Original plan: decode → resize (start 256×256) → uint8 → `cache/`, parallel over 64 threads. **Layout: one file per Series** on the `D:` bind mount (note 001): per-Slice files would cost ~53 min of opens per epoch at ~260 files/s; per Series (~24 400 files, ~2.2 MB) is bandwidth-bound at ~6 min per full 54 GB epoch, so shards gain at most ~1.5 min. Planned for milestone 5 (decided 2026-09-25, replaces the named-volume idea in note 001): **Cache in RAM, `D:` as the master copy.** At container start the Cache version in use is copied once from `/workspace/cache` into a size-capped `tmpfs` mount (~6 min for 54 GB at 155 MB/s). Training reads only that copy (container-filesystem reads measured 6.3 GB/s cached). A lost copy is reloaded from `D:`. It fits a 256² (~52 GB) or 384² (~118 GB) Cache in the WSL VM's ~283 GB, not 512² (~210 GB). Swap is 0, so the `tmpfs` cap must leave room for NCCL and DataLoader shared memory (today's `shm_size` is 64 GB). All ranks and workers memory-map the same files, so there is one copy in RAM, not one per process. Keep one long-lived container per training session. Record as an ADR once implemented and measured. Slice paths come from `cache/manifest.parquet`; nothing walks `Z:` again. 819 635 Slices at 695 KB mean; keep every Slice (Axial p95 is 144) and let the sampler subsample. ~2–4 h.
5. **Baseline**: per-Series 2.5D encoder (`convnext_tiny.in12k_ft_in1k`, `docs/research/models.md` §8) → Study-level aggregation → 12 sigmoids; CV split by Study; macro AUC. Submission notebook that runs offline in < 9 h. Backbone A/B, 2 seeds each: ConvNeXt V2-T (`fcmae_ft_in22k_in1k`) and DINOv3 ConvNeXt-T; the forum's one controlled backbone test was within seed noise, so expect small differences and spend more on Derived Labels.
6. **Derived Labels** from Reports (multilingual: en/es/tr/hr/el/de/bg/nl/fr) are the main training signal, since only 58 Studies are Labelled. Validate the rules and the model on the 58 Labelled Studies; treat them as a held-out set, not as training data, until the rules are trusted.
7. **Iterate**: architecture, resolution, Series selection by plane/contrast, ensembling (backbone shortlist: CoAtNet, DINOv2 ViT-S/14, EfficientNetV2-S; OrthoFoundation frozen features as a stretch, `docs/research/backbone-starting-point.md`). Keep the efficiency track in mind.
8. **Final week**: freeze, select 2 submissions, package weights as a Kaggle dataset.

## Tooling to add once code exists

- `.claude/skills/`: `run-experiment` (config → container run → `docs/experiments/` note) and `smoke-test` (tiny subset end-to-end before any long run), once their scripts exist. `validate-submission` is done.
- A `PreToolUse` hook that tails training-script output so logs stay out of context.

## Open questions

- Answered 2026-09-17: 4 407 Studies, 58 Labelled. The Derived Label path is the model's training signal, not an extension.
- How to derive labels across nine languages: per-language keyword rules, a translation step in the Prep Env, or a multilingual model; and how to measure them on 58 Labelled Studies without overfitting the rules to them.
- What does a 9 h offline notebook budget allow for ~1300 Studies × several Series? Sets the inference cost ceiling per Study.
- Which Series (plane × contrast) carry which Findings? Drives Series selection and per-Finding heads.
