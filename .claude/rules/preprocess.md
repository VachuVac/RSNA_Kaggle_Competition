---
paths:
  - "src/rsna/preprocess/**"
  - "src/rsna/data/**"
  - "scripts/download*"
  - "scripts/preprocess*"
---

# Download and preprocessing code

Runs in the Prep Env on Windows; the only code that reads `Z:` (see `docs/adr/0001`, `docs/adr/0003`). The per-Series transform also runs in the Training Container and the Kaggle Runtime.

- Build every Raw Data path from `train_series.csv` / `test_series.csv`; the Slice filenames come from a one-time per-Series listing that is cached to a parquet manifest in `cache/`. Never `glob`, `os.walk` or `rglob` the share.
- Read each Slice exactly once. A Series becomes a Cache array only through the per-Series transform in `rsna.data.transform` (`docs/adr/0008`), which inference calls too; never reimplement one of its steps (order, normalisation, resize, exclusions) in the pass or anywhere else. A Cache version (`cache/<version>/`, laid out by `rsna.data.cache`) is named from that parameter object.
- Parallelise across threads or processes (64 threads available); the share is latency-bound, so many concurrent readers help.
- Decode with `rsna.data.raw.decode_slice` (pydicom + pylibjpeg, forced for all four transfer syntaxes: Explicit/Implicit VR LE, JPEG Lossless, JPEG 2000). The download is all Explicit VR LE (`docs/competition/README.md`); the hidden test set may not be. Log and skip undecodable Slices rather than crashing the pass, and never replace one with a blank Slice; record them in the Cache exclusions table (`cache/<version>/excluded.parquet`, written through `rsna.data.cache`). The manifest is the immutable record of the one walk of `Z:` and is never amended.
- `KAGGLEHUB_CACHE` must be set to the `Z:` path before any kagglehub call; assert it in the download script.
- The pass takes its paths from `configs/paths.yaml` profile `windows` (or an explicit raw root); the transform takes Slice paths as arguments and resolves none itself.
