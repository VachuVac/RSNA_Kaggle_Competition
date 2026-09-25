# Competition at a glance

Verbatim page copies (2026-09-16): `overview.md`, `dataset-description.md`, `rules.md`. Originals in `source/`. This file is the short version.

**URL**: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection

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

- `train.csv`: `StudyInstanceUID`, `Report` (multilingual free text), 12 binary label columns. **4 407 Studies; only 58 are Labelled**, the other 4 349 are Report-only (empty label cells).
- `train_series.csv` / `test_series.csv`: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane` (Sagittal/Coronal/Axial).
- `train_series/<Study>/<Series>/<SOP>.dcm`: one file per Slice. 24 371 train Series, median 5 per Study (3–14). Slices per Series: median 30, p5–p95 18–45, max 320 (Axial tail to 254). `Fat_Suppression` equals `Fluid_Sensitive` on every row.
- 819 640 files = 819 635 Slices (819 078 train + 557 test placeholder) + 5 CSVs, 569.76 GB in total, 569.2 GB of train Slices; mean 695 KB, median 526 KB, p95 1.8 MB per Slice. Kaggle names mixed transfer syntaxes (Explicit VR LE, Implicit VR LE, JPEG Lossless, JPEG 2000), but the download holds only Explicit VR LE: the first Slice of every one of the 24 458 Series was probed on 2026-09-24, and no Series' Slice sizes vary the way compressed files would. The hidden test set may still hold the others, so the Submission needs all four decoders. 86 allow-listed DICOM tags; the Raw Data sample (845 Slices, 2026-09-25) carries 70 of them (65 dataset + 5 file meta), with per-tag presence in `dicom-tags.md`. `ImagePositionPatient`, `ImageOrientationPatient`, `InstanceNumber`, `PixelSpacing`, `PhotometricInterpretation`, `PixelRepresentation` and `BitsStored` have a value on every Slice. `RescaleSlope`/`RescaleIntercept` are on no train Slice and on 284 of 557 test-placeholder Slices, so a missing Rescale must mean slope 1, intercept 0.
- `test_series/` in the download is a 3-Study, 15-Series placeholder. Report languages (heuristic): en 39 %, es 16 %, tr 12 %, hr 9 %, el 7 %, de 6 %, bg 5 %, nl 3 %, fr 2 %. Measured 2026-09-17 in `docs/experiments/000-data-audit.md`.

## Winners' obligations

Open-source the solution under CC-BY-NC 4.0, publish code + weights, short video, method write-up. Max team size 5. Data under the RSNA MIRA license: do not redistribute.
