# 000 — Data audit

**Date**: 2026-09-16  **Config**: none  **Commit**: see git log for this file

Not an experiment: the record of getting the Raw Data onto the share and what it contains.
The audit sections (Study counts, Series per Study, planes, languages) are filled by
`.scratch/milestone-1-prep-env-and-download/issues/06`.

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
| Download elapsed (first `start` → `exit=0` in the log, minus the interruption gap) | _pending_ |
| Extraction elapsed | _pending_ |
| `download_finalize.py`: `train.csv` rows from the tables path | _pending_ |
| `build_manifest.py`: enumeration elapsed, files on disk vs 819 640, missing/extra Series, Slices per Series (min/median/p95/max) | _pending_ |
| ADR written (only if the tool changed) | not needed |

## Audit

_Filled by issue 06._
