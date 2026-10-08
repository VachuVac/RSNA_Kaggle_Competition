---
name: submit-candidate
description: Take a finished training run to a scored competition entry - bundle, validate, hand the developer the one submit command, record the public LB score. Use when an experiment has finished and is a candidate (ADR-0011), or when the developer pastes back a submit result or score.
---

# Submit a candidate

Every finished candidate is submitted (ADR-0011): the public LB chooses between them. The containers hold no Kaggle credential (ADR-0007), so the work splits in three.

## 1. Container Agent: bundle and validate

1. The run is reported: `scripts/train.py --config configs/exp/<id>.yaml` has finished every unit, and its experiment note has the CV and the external check.
2. Commit everything. A `-dirty` bundle is refused by the submit command.
3. `python scripts/build_bundle.py --experiment <id>` (repeat `--experiment` to ensemble runs). It writes `bundle/` on the shared `D:` repo.
4. Run the notebook headless on the Raw Data sample with the bundle (`notebooks/submission.ipynb` says how) and check its `submission.csv` with the validate-submission skill. Do not hand over a bundle that fails a check.
5. `python scripts/submit.py --dry-run --profile container`. It must list the three datasets, the notebook push at the bundle's commit, and a message naming `<id>`.

Done when the dry run prints that plan. Then hand the developer step 2, word for word.

## 2. Developer: one command on the Windows host

From `D:\Vachuskuv_pruser\RSNA` in PowerShell:

```powershell
conda activate D:\Vachuskuv_pruser\envs\rsna-prep
python scripts/submit.py
```

It uploads only the changed datasets, pushes the notebook (internet off, T4 x2, original Kaggle Runtime), waits for its run on the placeholder test set and submits it. If it prints `submit by hand`, do the four clicks it lists. Usage, options and exit codes: `python scripts/submit.py --help`. When the score is in (hours: Kaggle reruns the notebook on the hidden test set), run `python scripts/submit.py --status` and paste its line for this submission, plus the run time shown on the notebook version's page.

## 3. Container Agent: record the score

In the experiment note's results (or a short section for a re-submission), record: the submission description, the notebook version, the public LB score, the Kaggle wall time, and the fallback count from the version's log (the `N Studies, F fallback` line). Put the LB score beside the CV and the external check, and update `docs/PLAN.md`.

Done when the note has the public LB score and PLAN says which candidate leads.

## When it fails

- `refused: ... -dirty`: commit, rebuild the bundle (step 1.3).
- A dataset version `failed` or a notebook run `ended error`: the message names the Kaggle page; the version's **Logs** say which cell. Fix in the container, rebundle, run again: unchanged datasets are skipped.
- The notebook run outlived the wait: when its page says complete, `python scripts/submit.py --version N --message "<description>"`.
