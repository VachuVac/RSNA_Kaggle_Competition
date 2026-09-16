# Raw Data lives on the Z: share; only the Cache is local

The Raw Data is 570 GB and `D:` has 211 GB free, so there is exactly one copy of the Raw Data, on the SMB share `Z:\Student\2025_Vachuska\RSNA\data`, and it is never duplicated to a local drive. Everything read per epoch (the preprocessed Cache, ~54–84 GB) lives on `D:`, because `Z:` has a 72× `stat()` and 16× read penalty (see `docs/environment.md`).

**Consequences**: every path into the Raw Data is built from `train_series.csv` / `test_series.csv`, never by walking the tree; the Preprocessing Pass is a one-time job; Windows (already authenticated to the share) is the only thing that reads `Z:`.
