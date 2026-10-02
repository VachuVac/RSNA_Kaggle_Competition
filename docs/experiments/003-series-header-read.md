# 003 — Series header read

**Date**: 2026-10-02  **Config**: none (`scripts/read_series_headers.py` defaults, 32 threads)  **Commit**: recorded with the run below

Not an experiment: the record of reading one header per Series from the Raw Data on `Z:`
(milestone 5, tickets 01 and 02, spec stories 13–17).

## Question

Two facts the milestone-5 design depends on are not in the Cache records:

1. **Does any patient have more than one Study?** If so, folds split by Study leak the same
   patient into train and validation, and folds are grouped by `PatientID` (ticket 04).
2. **Which image axis of each Series runs along patient left–right?** The Study-level mirror
   (ticket 08) reverses the Slice order where the Slice normal is along patient x and flips the
   image left–right where the row direction is. The expectation: Sagittal normal, Coronal and
   Axial row direction.

`scripts/read_series_headers.py` reads the first Slice (manifest order) of every Series, header
only, and writes `cache/series_headers.parquet`: split, Study, Series, the SOP read, `PatientID`,
`Laterality`, `BodyPartExamined`, `PatientPosition`, `ImageOrientationPatient` as `iop_0..5`
(`iop_0..2` the row direction, `iop_3..5` the column direction) and `error`. The report gives the
patients with more than one Study, the `Laterality` distribution, and per plane (Series
Descriptor `Anatomical_Plane`) the |cosine| with patient x of the row direction (`rows`), the
column direction (`columns`) and the normal, with the number of Series for which each axis is the
closest of the three to left–right.

## Training Container run on the Raw Data sample (2026-10-02)

25 Series of 5 Studies, 2.4 s. The pipeline works end to end; the numbers are too few to decide
anything.

```
python scripts/read_series_headers.py --profile container --raw-root cache/raw-sample --manifest cache/raw-sample/index.parquet
```

```
wrote cache/raw-sample/series_headers.parquet (25 Series in 0 s, 32 threads)

Series: 25, read errors: 0
Patients (distinct PatientID): 5; Studies without a PatientID: 0; Studies whose Series carry more than one PatientID: 0
Patients with more than one Study: 0
Laterality (Series): L 10, (none) 10, R 5
Studies with Series of both lateralities: 0
Series without an orientation: 0
```

| plane | axis | Series | closest to left-right | median | p05 | min |
|---|---|---|---|---|---|---|
| Axial | rows | 6 | 6 | 0.988 | 0.984 | 0.983 |
| Axial | columns | 6 | 0 | 0.143 | 0.001 | 0.000 |
| Axial | normal | 6 | 0 | 0.045 | 0.002 | 0.001 |
| Coronal | rows | 8 | 8 | 0.992 | 0.967 | 0.967 |
| Coronal | columns | 8 | 0 | 0.003 | 0.000 | 0.000 |
| Coronal | normal | 8 | 0 | 0.127 | 0.045 | 0.014 |
| Sagittal | rows | 11 | 0 | 0.158 | 0.000 | 0.000 |
| Sagittal | columns | 11 | 0 | 0.005 | 0.000 | 0.000 |
| Sagittal | normal | 11 | 11 | 0.987 | 0.949 | 0.949 |

On the sample, the expectation holds for every Series: Sagittal normal, Coronal and Axial rows.

How to read `rows` and `columns`: `rows` is the row direction, the way the image runs left to
right across its columns, so a mirror of such a Series flips the last array axis (W, the column
index). `columns` is the column direction, top to bottom, and a mirror flips H. The transform does
not transpose or rotate, so the same holds for the Cache arrays. In the sample, every Coronal and
Axial Series mirrors by flipping W, and every Sagittal Series by reversing the Slice order.

`Laterality` (0020,0060) has no value on 10 of the 25 Series. `ImageLaterality` (0020,0062) is not
one of Kaggle's 86 allow-listed tags (`docs/competition/dicom-tags.md`), so it cannot stand in.
The mirror and the folds do not need either tag.

## Runbook (Host Agent or developer, Windows PowerShell, Prep Env), ticket 02

Reads 24 386 headers on `Z:` (one Slice per Series, header bytes only) and writes
`cache\series_headers.parquet` (a few MB). It changes nothing else, so committing during the run
does no harm. Expected wall time: minutes (the Preprocessing Pass read ~135 Slices/s, 94 MB/s at 695 KB per
Slice; a header read is a fraction of a Slice). Progress lines go to the console, the report to
`logs\series-headers.log` too.

### 1. Prepare

```powershell
cd D:\Vachuskuv_pruser\RSNA
conda activate D:\Vachuskuv_pruser\envs\rsna-prep
git log --oneline -1
```

### 2. Read

```powershell
python scripts\read_series_headers.py --profile windows | Tee-Object -FilePath logs\series-headers.log
```

```powershell
Write-Host "exit $LASTEXITCODE"
```

Exit 0: every header read. Exit 1: some Series could not be read; their rows carry the error and
the report lists the first 20. Exit 2: the manifest or the Raw Data root is missing.

### 3. Paste back

The commit from step 1, the exit code, and `logs\series-headers.log`: the `wrote ...` line
(Series count and seconds) and the whole report, including the alignment table.

## Outcome on `Z:` (ticket 02)

Run 2026-10-02 13:15–13:28 by the developer in the Prep Env, commit `4134511`, 32 threads, exit 0.
The table is `cache/series_headers.parquet`; the console output is in `logs/series-headers.log`.

| | |
|---|---|
| Wall time | 757 s (12.6 min) for 24 386 headers, ~32 Series/s |
| Read errors | 0 |
| Distinct `PatientID` | 4 410 = 4 407 train + 3 test-placeholder Studies; every Study has one, and no Study's Series carry two |
| Patients with more than one Study | 0 |
| `Laterality` (Series) | none 12 377, R 5 988, L 5 926, RIGHT 59, LEFT 32, B 4; 25 Studies have Series of both lateralities |
| Series without an orientation | 0 |

Alignment with patient left–right (|cosine| with patient x):

| plane | axis | Series | closest to left–right | median | p05 | min |
|---|---|---|---|---|---|---|
| Axial | rows | 5 902 | 5 902 | 0.995 | 0.962 | 0.805 |
| Axial | columns | 5 902 | 0 | 0.064 | 0.000 | 0.000 |
| Axial | normal | 5 902 | 0 | 0.034 | 0.000 | 0.000 |
| Coronal | rows | 8 613 | 8 613 | 0.993 | 0.953 | 0.769 |
| Coronal | columns | 8 613 | 0 | 0.022 | 0.000 | 0.000 |
| Coronal | normal | 8 613 | 0 | 0.100 | 0.006 | 0.000 |
| Sagittal | rows | 9 871 | 0 | 0.115 | 0.002 | 0.000 |
| Sagittal | columns | 9 871 | 0 | 0.032 | 0.000 | 0.000 |
| Sagittal | normal | 9 871 | 9 871 | 0.992 | 0.942 | 0.756 |

## CV folds on the real tables (ticket 04)

`rsna.data.tables.assign_folds(study_table, headers, seed)`, 2026-10-02, on `train.csv` and
`cache/series_headers.parquet`. Grouping is by `PatientID`; with one Study per patient the groups
came out as single Studies, so the folds are Study-level groups. Seeds 0 and 1 give the same counts:

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Studies | 882 | 882 | 881 | 881 | 881 |
| Labelled Studies | 12 | 12 | 12 | 11 | 11 |

## Conclusion

1. **Folds are grouped by Study.** Every Study has its own `PatientID`, so no patient is seen
   with two Studies. This cannot prove there is no leakage: the organisers' anonymisation may give
   each Study a fresh `PatientID`, and then two Studies of one patient (both knees, a follow-up)
   look like two patients. Nothing else in the allow-listed tags links Studies, so grouping by
   Study is the best available. A CV score that later runs well above the leaderboard is a reason
   to suspect hidden repeats.
2. **The mirror plan holds for every Series.** In all 5 902 Axial and 8 613 Coronal Series the
   image rows (left to right across the image) are the axis closest to patient left–right, so the
   mirror flips columns; in all 9 871 Sagittal Series the Slice normal is, so the mirror reverses
   Slice order. The most oblique Series are still at |cos| ≥ 0.76 (≤ 41°). Ticket 08 takes the
   axis per Series from the table anyway, as specified.
3. **`Laterality` is not usable as an input** (out of scope for milestone 5 anyway): half the
   Series lack it, it is spelled four ways, and 25 Studies carry both sides.
