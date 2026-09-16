# Competition at a glance

Verbatim page copies (2026-09-16): `overview.md`, `dataset-description.md`, `rules.md`. Originals in `source/`. This file is the short version.

**URL**: https://www.kaggle.com/competitions/rsna-knee-abnormalities-detection

## Timeline (all 23:59 UTC)

| Date | |
|---|---|
| 2026-07-30 | start |
| **2026-10-15** | entry deadline: rules must be accepted by then; team-merger deadline |
| **2026-10-22** | **final submission deadline** |
| 2026-11-05 | winners' requirements (training code, video, method description) |

## Task and metric

- Per-Study probability for 12 Findings. Metric: **macro-averaged ROC AUC** across the 12.
- Submission: `submission.csv`, header exactly as `sample_submission.csv`, one row per test `StudyInstanceUID`.
- ~1300 test Studies. Prevalence is **not guaranteed equal** across train / public LB / private LB.

## Submission constraints (Code Competition)

- Submitted via a **Kaggle Notebook**; the `test_series/` folder is swapped for the real test set at scoring.
- ≤ **9 hours** runtime (CPU or GPU notebook). **Internet disabled.**
- Freely and publicly available external data and pretrained models are allowed (upload as Kaggle datasets/models).
- `Report` is **not** available at test time.
- 5 submissions/day; 2 final submissions selected.

## Efficiency track

Separate prizes ranked by a score combining private-LB metric and evaluation wall-time (minimise). A submission must beat `sample_submission.csv` and be one of the team's selected submissions. Cheap, fast inference has its own payoff.

## Data

- `train.csv`: `StudyInstanceUID`, `Report` (multilingual free text), 12 binary label columns. Only a small subset of Studies carry annotated labels; the rest are Report-only.
- `train_series.csv` / `test_series.csv`: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane` (Sagittal/Coronal/Axial).
- `train_series/<Study>/<Series>/<SOP>.dcm`: one file per Slice. 20–45 Slices per Series typical (median 30), long tail to a few hundred.
- 819 640 files, 569.76 GB. Mixed transfer syntaxes: Explicit VR LE, Implicit VR LE, JPEG Lossless, JPEG 2000. 86 allow-listed DICOM tags.
- Estimates to confirm from `train.csv`: ~27 000 Series, ~6–7 000 Studies, ~695 KB/Slice (≈512² 16-bit).

## Winners' obligations

Open-source the solution under CC-BY-NC 4.0, publish code + weights, short video, method write-up. Max team size 5. Data under the RSNA MIRA license: do not redistribute.
