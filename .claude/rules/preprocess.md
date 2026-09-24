---
paths:
  - "src/rsna/preprocess/**"
  - "src/rsna/data/**"
  - "scripts/download*"
  - "scripts/preprocess*"
---

# Download and preprocessing code

Runs in the Prep Env on Windows; the only code that reads `Z:` (see `docs/adr/0001`, `docs/adr/0003`).

- Build every Raw Data path from `train_series.csv` / `test_series.csv`; the Slice filenames come from a one-time per-Series listing that is cached to a parquet manifest in `cache/`. Never `glob`, `os.walk` or `rglob` the share.
- Read each Slice exactly once; write uint8 arrays to `cache/<version>/`, where `<version>` encodes resolution and windowing.
- Parallelise across threads or processes (64 threads available); the share is latency-bound, so many concurrent readers help.
- Decode with `rsna.data.raw.decode_slice` (pydicom + pylibjpeg, forced for all four transfer syntaxes: Explicit/Implicit VR LE, JPEG Lossless, JPEG 2000). The download is all Explicit VR LE (`docs/competition/README.md`); the hidden test set may not be. Log and skip undecodable Slices; record them in the manifest rather than crashing the pass.
- Keep intensity normalisation per Series (not per Slice, not global): intensities vary across scanners.
- `KAGGLEHUB_CACHE` must be set to the `Z:` path before any kagglehub call; assert it in the download script.
- Paths come from `configs/paths.yaml` profile `windows`.
