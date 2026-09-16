# RSNA Knee Abnormality Detection

Kaggle competition entry (solo). Predict per-study probability of 12 findings from knee MRI DICOM series.
Final submission deadline: **2026-10-22 23:59 UTC**. Metric: macro-averaged ROC AUC over the 12 labels.

## Read first

- `docs/PLAN.md`: current milestone, next steps, open questions. Update it when state changes.
- `docs/competition/README.md`: submission constraints (notebook-only, 9 h, no internet). Read before touching inference code.
- `docs/environment.md`: the machine, drives, Docker, CUDA ceiling, measured disk speeds.
- `CONTEXT.md`: vocabulary (Study / Series / Slice / Finding / Cache). Use these words exactly.
- `docs/adr/`: why the architecture is the way it is. Check before proposing to change it.

## Hard rules

Each one has cost hours or broken the machine. Details and reasons in `docs/environment.md`.

1. **Raw data lives only on `Z:\Student\2025_Vachuska\RSNA\data`.** It is 570 GB and does not fit on `D:` (211 GB free). Never copy, download, or extract it to `D:` or `C:`.
2. **Never enumerate the dataset tree** (`glob`, `os.walk`, `rglob`, `find`) on `Z:`. Build every path from `train_series.csv` / `test_series.csv`. 820k files at 305 stat/s is 45 min just to list.
3. **The container never sees `Z:`.** Bind-mount only `D:\Vachuskuv_pruser\RSNA`. A `Z:` mount fails silently as an empty directory.
4. **Docker images must be CUDA ≤ 12.8.** Driver 573.24 rejects CUDA ≥ 12.9 and we have no admin to update it.
5. **`KAGGLEHUB_CACHE` must point at `Z:` before any download**; the default is on `C:` (19 GB free).
6. **Decode DICOM once** into `cache/` (local uint8 arrays); training reads only the cache.
7. **`F:` is off-limits** (belongs to someone else). `C:` is the system drive, nearly full.
8. **`Report` is never an inference input.** It exists only in `train.csv`; use it for training-time label derivation only.

## Two environments

- **Windows conda env** (`env/windows-prep/`): download and one-time preprocessing. The only thing that touches `Z:`.
- **Docker container** (`env/docker/`): all training and inference development. Linux, 4× A5000, NCCL.

Code that runs in both must not assume either OS; paths come from `configs/paths.yaml`, never hard-coded.

## Layout

- `src/rsna/`: importable package (`data`, `preprocess`, `models`, `train`, `infer`). Logic lives here.
- `scripts/`: thin CLI entrypoints that call into `src/rsna`.
- `configs/`: YAML per experiment. One config = one reproducible run.
- `notebooks/`: exploration and the Kaggle submission notebook. Never the only home of logic.
- `docs/experiments/`: one Markdown note per experiment (config, CV score, LB score, what changed).
- `cache/`, `checkpoints/`, `submissions/`: large local artefacts, git-ignored.
- `.scratch/`: local issue tracker for the engineering skills (git-ignored).

## Working conventions

- Commit small and often; the deadline is close and experiments must be reproducible from a commit + config.
- Before a multi-hour run: checkpoint every epoch, log to `docs/experiments/`.
- Validate any submission file against `docs/competition/sample_submission.csv` (same header, 12 label columns, one row per `StudyInstanceUID`).
- Prefer CV score over public LB; prevalence differs across train / public / private (see `docs/competition/README.md`).

## Agent skills

### Issue tracker

Local markdown: issues and specs live as files under `.scratch/<feature>/` (git-ignored). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root, ADRs in `docs/adr/`. See `docs/agents/domain.md`.
