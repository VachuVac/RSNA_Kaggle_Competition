# Prep Env (Windows conda)

Purpose: download the Raw Data to `Z:` and run the Preprocessing Pass into `cache/`. The only environment that touches `Z:`. Not for training (see `docs/adr/0002`).

Planned packages: kagglehub, pydicom, pylibjpeg, pylibjpeg-libjpeg, pylibjpeg-openjpeg, numpy, pillow, pandas, pyarrow, pyyaml.

Before any download, in the same shell:

    set KAGGLEHUB_CACHE=Z:\Student\2025_Vachuska\RSNA\data\.kagglehub

`environment.yml` to be written when the env is built (milestone 1 in `docs/PLAN.md`).
