# 000 — Data audit

**Date**: 2026-09-16 → 2026-09-17  **Config**: none  **Commit**: see git log for this file

Not an experiment: the record of getting the Raw Data onto the share and what it contains.
The audit section is the output of `scripts/audit_data.py` (issue 06).

## Download

### How kagglehub 1.0.2 fetches a competition (read from its source, `http_resolver.py`, `clients.py`)

- One HTTP request for the whole bundle, streamed to `<KAGGLEHUB_CACHE>/competitions/<slug>.archive`.
- If the server answers `Accept-Ranges: bytes`, a rerun resumes from the archive's current size with a
  `Range` header; otherwise it starts over (`_download_file` opens the archive with `wb`).
- Then `zipfile` extracts into `<slug>/` (single-threaded, over SMB: expect ~3–5 h for 820k files),
  deletes the archive and touches `<slug>.complete`. Transient space is therefore ~2× 570 GB on `Z:`.
- Killing it during extraction keeps the archive; if resume is supported the rerun sees "already complete" and
  only re-extracts, otherwise it re-downloads. So do not interrupt the extraction phase on purpose.
- `download.ps1` sets `TQDM_MININTERVAL=60`: one progress line per minute in `logs/download.log`; the last
  one before extraction starts carries the archive size.

### Procedure (user runs these in their own PowerShell window, never from an agent terminal)

```powershell
cd D:\Vachuskuv_pruser\RSNA
powershell -ExecutionPolicy Bypass -File scripts\download.ps1 -DryRun      # must end with exit=0
powershell -ExecutionPolicy Bypass -File scripts\download.ps1              # full run; Ctrl+C after ~3 min
(Get-Item Z:\Student\2025_Vachuska\RSNA\data\.kagglehub\competitions\rsna-knee-abnormality-detection.archive).Length
powershell -ExecutionPolicy Bypass -File scripts\download.ps1              # rerun: look for "Resuming download from N bytes"
```

Resumed → let it run to completion. Restarted (the archive size drops back to ~0 and no "Resuming" line) →
stop, and switch the script to the Kaggle CLI before repeating the test (record the switch in an ADR).

When `download.ps1` ends with `exit=0`, the agent runs, in the Prep Env:

```powershell
D:\Vachuskuv_pruser\envs\rsna-prep\python.exe scripts\download_finalize.py
D:\Vachuskuv_pruser\envs\rsna-prep\python.exe scripts\build_manifest.py     # one walk of Z:, writes cache\manifest.parquet, exit 1 if a Series is missing
```

### Outcome

| Item | Value |
|---|---|
| Interruption test: resumed / restarted | **Resumed.** Ctrl+C at 3:00 with 8 568 963 072 bytes on disk; rerun logged `Resuming download from 8568963072 bytes (256449922604 bytes left)`, so Kaggle sends `Accept-Ranges: bytes`. |
| Tool used | kagglehub 1.0.2; no switch needed, no ADR |
| Archive bytes (from the Resuming line; the extracted tree's bytes and 819 640-file count come from issue 05's manifest) | 265 018 885 676 (247 GB compressed; the 570 GB figure is the extracted size). Rate ~38 MB/s, ETA ~1 h 55 min for the archive. |
| Download elapsed (first `start` → `exit=0` in the log, minus the interruption gap) | **~1 h 55 min** net: 17:14:30 start → 19:12:53 archive complete (1 h 58 min wall), minus the 3 min 40 s Ctrl+C gap (17:18:00 → 17:21:42 resume). Steady 38.7 MB/s. |
| Extraction elapsed | **5 h 12 min 38 s** (19:12:53 `Extracting files...` → 00:25:31 `exit=0`), single-threaded `zipfile` over SMB. |
| `download_finalize.py`: `train.csv` rows from the tables path | 4 407 rows, 14 columns (`StudyInstanceUID`, `Report`, 12 Findings); `logs/finalize.log` |
| `build_manifest.py`: enumeration elapsed, files on disk vs 819 640, missing/extra Series, Slices per Series (min/median/p95/max) | **1 053 s (17.5 min)** for the one walk, 2026-09-17 07:57–08:14 UTC, `logs/build_manifest.log`. **819 635** Slices on disk vs Kaggle's 819 640 files: one listing of the raw root shows exactly five CSVs and the two split directories, and Slices + CSVs sum to 569.76 GB, Kaggle's figure; `EXPECTED_FILES` is now 819 635 so the verifier reports a match. Missing Series 0, extra Series 0, Studies without Series 0; verdict OK. Slices per Series min 11 / median 30 / p95 45 / max 320. Manifest: `cache/manifest.parquet`, 64 MB, 819 635 rows. |
| ADR written (only if the tool changed) | not needed |

## Audit

Tables pasted from `scripts/audit_data.py --out logs/audit.md` (`rsna.data.audit.audit_tables`),
run 2026-09-17 on `cache/tables/*.csv` and `cache/manifest.parquet`; rerun the script to
reproduce them. Nothing here touched the share. Languages come from `rsna.preprocess.reports.detect_language`,
a script-and-stopword heuristic (Greek and Cyrillic by script, Latin by function words), so the
language rows are approximate; the one `other` is a Croatian Report short on marker words.

### Studies

| item | count |
|---|---|
| train Studies (train.csv) | 4,407 |
| Labelled Studies | 58 |
| Report-only Studies | 4,349 |
| partially labelled Studies | 0 |
| train Studies (train_series.csv) | 4,407 |
| train Series | 24,371 |
| test Studies (test_series.csv) | 3 |
| test Series | 15 |

### Finding prevalence

| Finding | positives | prevalence |
|---|---|---|
| ACL | 24 | 41.4% |
| MCL | 9 | 15.5% |
| Medial Meniscus | 26 | 44.8% |
| Lateral Meniscus | 23 | 39.7% |
| Medial OA | 15 | 25.9% |
| Lateral OA | 11 | 19.0% |
| PF OA | 21 | 36.2% |
| Effusion | 35 | 60.3% |
| Synovitis | 27 | 46.6% |
| Baker's | 12 | 20.7% |
| Contusion | 19 | 32.8% |
| Fracture | 18 | 31.0% |

### Series per Study

| Series | train | test |
|---|---|---|
| 3 | 1 | 0 |
| 4 | 675 | 0 |
| 5 | 2,299 | 3 |
| 6 | 698 | 0 |
| 7 | 310 | 0 |
| 8 | 145 | 0 |
| 9 | 176 | 0 |
| 10 | 74 | 0 |
| 11 | 21 | 0 |
| 12 | 5 | 0 |
| 13 | 2 | 0 |
| 14 | 1 | 0 |

### Plane and contrast

| Anatomical_Plane | Fluid_Sensitive = 0 | Fluid_Sensitive = 1 |
|---|---|---|
| Sagittal | 5,197 | 4,667 |
| Coronal | 3,985 | 4,624 |
| Axial | 1,179 | 4,719 |

`Fat_Suppression` equals `Fluid_Sensitive` on every train row: True

### Report languages

| language | Studies |
|---|---|
| en | 1,736 |
| es | 683 |
| tr | 546 |
| hr | 404 |
| el | 321 |
| de | 262 |
| bg | 220 |
| nl | 153 |
| fr | 81 |
| other | 1 |

### Slices per Series

| scope | min | p5 | median | mean | p95 | max |
|---|---|---|---|---|---|---|
| train Series | 11 | 18 | 30 | 33.6 | 45 | 320 |

| Anatomical_Plane | Series | min | p5 | median | mean | p95 | max |
|---|---|---|---|---|---|---|---|
| Sagittal | 9,864 | 11 | 19 | 30 | 34.6 | 51 | 320 |
| Coronal | 8,609 | 11 | 16 | 30 | 28.3 | 38 | 80 |
| Axial | 5,898 | 12 | 19 | 32 | 39.8 | 144 | 254 |

### Bytes per Slice

| scope | min | p5 | median | mean | p95 | max |
|---|---|---|---|---|---|---|
| train Slices | 52,788 | 132,550 | 525,812 | 694,872.5 | 1,844,684 | 3,236,044 |

train split total: 569,154,778,424 bytes (569.2 GB)

### What the numbers mean for the plan

- **Labelled Studies are 58 of 4 407 (1.3 %).** The competition README's "small subset" is
  tiny. Supervised training on 58 Studies cannot work alone; Derived Labels from Reports move
  from "extension" (milestone 6) to the critical path, and the 58 Labelled Studies become the
  validation set for both the label rules and the model.
- Prevalence among the 58 is high for every Finding (15–60 %): they were chosen to be positive-rich,
  not sampled at random, so they do not estimate test prevalence.
- Nine Report languages; English is 39 %. Label derivation has to be multilingual from the start
  (keyword rules per language, or a multilingual model in the Prep Env).
- `Fat_Suppression` duplicates `Fluid_Sensitive` on every row: the Series Descriptor carries
  plane × fluid-sensitivity only, six Series types. A Study has a median of 5 Series (4–6 for 83 %).
- Slices per Series: median 30, p95 45, but Axial has a long tail (p95 144, max 254) and Sagittal
  reaches 320. A fixed Slice budget of ~32 per Series covers the median; the Cache should keep all
  Slices and let the sampler subsample.
- Bytes per Slice: mean 695 KB, median 526 KB, p95 1.8 MB; the ≈512² 16-bit estimate holds for the
  median, with larger matrices in the tail. The extracted train split is 569.2 GB.
- The test split on disk is a 3-Study, 15-Series, 557-Slice placeholder (5 Series each); the
  real ~1 300 Studies appear only at scoring.
