# Plan

Living document: current state, what is next, what is unknown. Update when state changes; history is in git.

**Deadline**: final submission 2026-10-22 23:59 UTC (~5 weeks from 2026-09-16). Rules must be accepted on Kaggle by 2026-10-15.

## State (2026-09-16)

Done:
- Docker Desktop working with WSL2 backend, VHDX on `D:`, GPU verified in-container (4× A5000).
- CUDA ceiling established (≤ 12.8). Base images confirmed.
- `Z:` cleaned of stale Docker files.
- Repo structure created; competition docs captured under `docs/competition/`. Conventions researched in `docs/research/agentic-repo-structure.md`.

Not done:
- No Kaggle API token (`~/.kaggle/kaggle.json` absent).
- Competition rules not yet accepted on the site (download 403s without it).
- No environments built, nothing downloaded, no code.

## Milestones

1. **Unblock the download** (critical path, start first)
   - Accept rules on Kaggle; create API token.
   - Build the Prep Env (`env/windows-prep/environment.yml`).
   - Set `KAGGLEHUB_CACHE` to `Z:`; test resumability on a tiny competition first.
   - Download to `Z:\Student\2025_Vachuska\RSNA\data`. 570 GB: ~1.5 h at 1 Gbps, ~13 h at 100 Mbps.
   - Verify by file count (expect 819 640) and CSV row counts; do not trust silent success.
2. **Training Container** (parallel with download): `env/docker/Dockerfile` + `compose.yaml`, mount `D:\Vachuskuv_pruser\RSNA` only.
3. **Data audit**: from `train.csv` / `train_series.csv` confirm Study count, Labelled vs Report-only split, Series per Study, plane/contrast distribution, Report languages. Record in `docs/experiments/000-data-audit.md`.
4. **Preprocessing Pass**: decode → resize (start 256×256) → uint8 → `cache/`, parallel over 64 threads, paths built from `train_series.csv`. ~2–4 h. Write a manifest (parquet) so nothing ever walks `Z:` again.
5. **Baseline**: per-Series 2.5D/3D encoder → Study-level aggregation → 12 sigmoids; CV split by Study; macro AUC. Submission notebook that runs offline in < 9 h.
6. **Derived Labels** from Reports (multilingual) to extend training beyond Labelled Studies; measure the gain on CV against Labelled Studies only.
7. **Iterate**: architecture, resolution, Series selection by plane/contrast, ensembling. Keep the efficiency track in mind.
8. **Final week**: freeze, select 2 submissions, package weights as a Kaggle dataset.

## Tooling to add once code exists

- `.claude/skills/`: `run-experiment` (config → container run → `docs/experiments/` note) and `smoke-test` (tiny subset end-to-end before any long run), once their scripts exist. `validate-submission` is done.
- A `PreToolUse` hook that tails training-script output so logs stay out of context.
- Install `ruff` and `pre-commit` in the Prep Env (`pre-commit install`, then `pre-commit autoupdate` to pin verified hook revisions) so nbstripout and ruff run on commit and the format-on-edit hook becomes active.

## Open questions

- Does `kagglehub` resume a partial 570 GB download cleanly, or is the Kaggle CLI safer? Does it need ~2× transient space (zip + extracted)?
- Actual Study count and Labelled vs Report-only split (decides how much the Derived Label path matters).
- What does a 9 h offline notebook budget allow for ~1300 Studies × several Series? Sets the inference cost ceiling per Study.
- Which Series (plane × contrast) carry which Findings? Drives Series selection and per-Finding heads.
