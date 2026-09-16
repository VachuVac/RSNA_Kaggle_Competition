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

## Finding code

Every concern has exactly one home, listed here. **Read this index first and open only the owning module**; search the tree only if the index has no entry, and then add one. When you create a module, add its line here in the same commit. When you find logic living outside its home, move it rather than extend it.

| Concern | Home | Entrypoint |
|---|---|---|
| Paths, config loading, env profile (`windows` / `container` / `kaggle`) | `src/rsna/config.py` | reads `configs/paths.yaml` |
| Reading `train.csv` / `*_series.csv`, Study/Series tables, CV folds | `src/rsna/data/tables.py` | |
| Raw Data access: building Slice paths from the manifest, DICOM decode | `src/rsna/data/raw.py` | |
| Cache format: reading/writing uint8 arrays, cache versioning | `src/rsna/data/cache.py` | |
| Datasets and samplers for training (`torch.utils.data`) | `src/rsna/data/dataset.py` | |
| Download from Kaggle to `Z:` | `src/rsna/preprocess/download.py` | `scripts/download.py` |
| Preprocessing Pass: Raw Data → manifest → Cache | `src/rsna/preprocess/` | `scripts/preprocess.py` |
| Derived Labels from Reports | `src/rsna/preprocess/reports.py` | `scripts/derive_labels.py` |
| Model architectures (encoders, Study-level aggregation, heads) | `src/rsna/models/` | |
| Training loop, losses, metrics (macro AUC), checkpointing | `src/rsna/train/` | `scripts/train.py --config configs/exp/NNN.yaml` |
| Inference, TTA, ensembling, `submission.csv` writing and validation | `src/rsna/infer/` | `scripts/predict.py`, `notebooks/submission.ipynb` |
| Per-experiment configs | `configs/exp/NNN-slug.yaml` | |
| Prep Env definition | `env/windows-prep/environment.yml` | |
| Training Container definition | `env/docker/Dockerfile`, `compose.yaml` | |
| Tests (fast, synthetic tensors; no Raw Data) | `tests/test_<module>.py` | `python -m pytest` |
| Experiment notes | `docs/experiments/NNN-slug.md` | template in `TEMPLATE.md` |

Other directories: `notebooks/` is exploration only, never the sole home of logic. `cache/`, `checkpoints/`, `submissions/` are large local artefacts, git-ignored and read-denied. `.scratch/` is the local issue tracker.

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
