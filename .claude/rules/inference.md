---
paths:
  - "src/rsna/infer/**"
  - "scripts/predict*"
  - "notebooks/submission*"
---

# Inference and submission code

Runs inside a Kaggle notebook at scoring time. Constraints from `docs/competition/README.md`:

- No internet: every weight, package and helper must be attached as a Kaggle dataset/model or vendored.
- Hard 9 h wall-clock for ~1300 Studies. Budget per-Study cost explicitly and log it; the efficiency track rewards speed.
- Inputs are only `test.csv`, `test_series.csv`, `test_series/`. `Report` does not exist at test time.
- Output is `submission.csv` in `/kaggle/working`: header identical to `docs/competition/sample_submission.csv`, one row per `StudyInstanceUID` in `test.csv`, probabilities in [0, 1]. Validate before writing.
- The example `test_series/` has 3 Studies; the real one differs in size and prevalence. Never assume counts.
- A test Series reaches the model only through `rsna.data.transform` with the parameters of the Cache version the model was trained on (`docs/adr/0008`); never re-derive order, normalisation or resize here.
- Paths come from `configs/paths.yaml` profile `kaggle`.
