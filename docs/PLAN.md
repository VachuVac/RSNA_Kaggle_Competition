# Plan

Living document: current state, what is next, what is unknown. Update when state changes; history is in git.

**Deadline**: final submission 2026-10-22 23:59 UTC (~5 weeks from 2026-09-16). Rules must be accepted on Kaggle by 2026-10-15.

## State (2026-09-16)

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
- Manifest builder and verifier (`rsna.preprocess.manifest`, `scripts/build_manifest.py`): one `os.scandir` walk of `windows.raw` → `cache/manifest.parquet` (split, Study, Series, SOP, relpath, size); report vs `train_series.csv` + `test_series.csv` (`rsna.data.tables.load_series_table`) with missing/extra Series, Studies with no Series, Slices-per-Series summary; exit 1 on a missing Series. Tested on synthetic trees only; not yet run on the real tree (download in progress).

Not done:
- No Kaggle API token (`~/.kaggle/kaggle.json` absent).
- Competition rules not yet accepted on the site (download 403s without it).
- Training Container not built; nothing downloaded.

## Milestones

1. **Unblock the download** (critical path, start first)
   - Accept rules on Kaggle; create API token.
   - Run `scripts\download.ps1 -DryRun` (fetches `sample_submission.csv` only) to confirm auth and the `Z:` cache; then the full run without the flag.
   - Follow the runbook in `docs/experiments/000-data-audit.md`: interruption test, full run (570 GB: ~1.5 h at 1 Gbps, ~13 h at 100 Mbps, plus ~3–5 h extraction), then `scripts/download_finalize.py`, then `scripts/build_manifest.py`.
   - Verify by the manifest report (expect 819 640 files, zero missing Series) and CSV row counts; do not trust silent success. Record the numbers in `000-data-audit.md` (issue 06).
2. **Training Container** (parallel with download, start as soon as the download is running): `env/docker/Dockerfile` + `compose.yaml`, mount `D:\Vachuskuv_pruser\RSNA` at `/workspace` only, `--gpus all`.
   - Build it as a dev container that also hosts **Claude Code** (Node + `claude` on top of the PyTorch image). Decision: all training and inference work is driven by an agent *inside* the container; the host agent handles only the Windows side (`Z:`, download, Preprocessing Pass). The container holds no secrets and cannot reach `Z:` or the user profile, so its blast radius is the repo directory.
   - Fallback if the in-container agent misbehaves on this Docker Desktop install: run the agent on the host with the container as a plain runtime.
3. **Data audit**: from `train.csv` / `train_series.csv` confirm Study count, Labelled vs Report-only split, Series per Study, plane/contrast distribution, Report languages. Record in `docs/experiments/000-data-audit.md`.
4. **Preprocessing Pass**: decode → resize (start 256×256) → uint8 → `cache/`, parallel over 64 threads, paths built from `train_series.csv`. ~2–4 h. Slice paths come from `cache/manifest.parquet` (milestone 1); nothing walks `Z:` again.
5. **Baseline**: per-Series 2.5D/3D encoder → Study-level aggregation → 12 sigmoids; CV split by Study; macro AUC. Submission notebook that runs offline in < 9 h.
6. **Derived Labels** from Reports (multilingual) to extend training beyond Labelled Studies; measure the gain on CV against Labelled Studies only.
7. **Iterate**: architecture, resolution, Series selection by plane/contrast, ensembling. Keep the efficiency track in mind.
8. **Final week**: freeze, select 2 submissions, package weights as a Kaggle dataset.

## Tooling to add once code exists

- `.claude/skills/`: `run-experiment` (config → container run → `docs/experiments/` note) and `smoke-test` (tiny subset end-to-end before any long run), once their scripts exist. `validate-submission` is done.
- A `PreToolUse` hook that tails training-script output so logs stay out of context.

## Open questions

- Actual Study count and Labelled vs Report-only split (decides how much the Derived Label path matters).
- What does a 9 h offline notebook budget allow for ~1300 Studies × several Series? Sets the inference cost ceiling per Study.
- Which Series (plane × contrast) carry which Findings? Drives Series selection and per-Finding heads.
