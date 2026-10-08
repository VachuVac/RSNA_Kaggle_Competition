# 009 — Baseline: 5 folds on Derived Labels v0

**Date**: 2026-10-06  **Config**: `configs/exp/009-baseline.yaml` (base defaults, `targets: derived-v0`, `hold_out_labelled: true`)  **Commit**: `d316595`

Milestone 5 ticket 15 (spec stories 5–6, 47, 62–66, 83). The first real model: ConvNeXt-T 2.5D Slice
encoder, bi-GRU + attention-MIL Series tokens, Finding queries (ADR-0009), 10 epochs, 5 folds ×
seed 0, trained on the Training Target version `derived-v0` (note 008) with the 58 Labelled Studies
held out of training and fold validation. 3 GPUs, `torch.compile`, the Cache read from RAM.

## Question

1. What macro AUC does the baseline reach on Derived-Label CV, per fold and per Finding?
2. How does that compare with the external check: all five fold models (`best` each) averaged on the
   58 held-out Labelled Studies, scored against their annotations?
3. Does the Submission notebook run with these checkpoints and pass `validate-submission`?

## Setup

```
python scripts/train.py --config configs/exp/009-baseline.yaml      # --gpus 0,1,2 (default)
```

- Trained Studies: 4 407 train Studies − 58 Labelled (held out) − 32 whose Report failed to label
  (weight 0 everywhere) = 4 317, ~3 450 train and ~865 validation per fold.
- **Synovitis is untrained.** `derived-v0` gives Synovitis weight 0 on every Report-only Study (note
  008), and the hold-out removes the only Studies with a Synovitis weight. Fold validation skips it,
  so CV and the `best` choice are over 11 Findings, and its column in the external check and the
  Submission comes from an untrained head.
- Folds: `assign_folds(cv_seed 0)` (note 003).

## Results

One segment, no stop: 13:25–19:37 UTC (6 h 12 min), exit 0. The `best` epoch is the last (epoch 9)
in every fold. Fold-validation macro AUC on Derived Labels v0, 11 Findings (Synovitis skipped in
every fold):

| Fold | train / validation Studies | macro AUC | per-Finding notes |
|---|---|---|---|
| 0 | 3 451 / 866 | 0.8366 | |
| 1 | 3 458 / 859 | 0.8355 | |
| 2 | 3 454 / 863 | 0.7975 | |
| 3 | 3 454 / 863 | **0.6933** | stalled in training (below) |
| 4 | 3 451 / 866 | 0.8471 | |
| **CV mean** | | **0.8020** | 0.829 without fold 3 |
| Public LB | | **0.871** (with the Synovitis proxy) | |

Per Finding, mean over the 5 folds (CV, Derived Labels) beside the **external check** (the mean of
the five `best` models on the 58 held-out Labelled Studies, scored against their annotations):

| Finding | CV | external (58) |
|---|---|---|
| ACL | 0.805 | 0.931 |
| MCL | 0.742 | 0.655 |
| Medial Meniscus | 0.827 | 0.895 |
| Lateral Meniscus | 0.733 | 0.735 |
| Medial OA | 0.845 | 0.989 |
| Lateral OA | 0.798 | 0.845 |
| PF OA | 0.774 | 0.793 |
| Effusion | 0.831 | 0.955 |
| Synovitis | n/a | 0.500 (constant) |
| Baker's | 0.854 | 0.962 |
| Contusion | 0.775 | 0.870 |
| Fracture | 0.839 | 0.886 |
| **macro** | **0.802** (11) | **0.835** (12), 0.865 (11) |

External check of each fold model alone (macro over 12 / 11): fold 0 0.840 / 0.871, fold 1 0.831 /
0.861, fold 2 0.775 / 0.800, fold 3 **0.664 / 0.679**, fold 4 0.824 / 0.853. The 5-model mean is
0.835 / 0.865; without fold 3 it is 0.837 / 0.868. Averaging hides most of fold 3's weakness, but
fold 3 adds nothing.

- **The external check beats Derived-Label CV** (0.865 vs 0.802 over the same 11 Findings). Derived
  Labels are noisy targets (locked κ 0.581, note 008), so CV against them understates the model.
  The 58 annotated Studies are the better yardstick, though small: one Labelled MCL positive is
  1/9 of that Finding's positives. MCL is the one Finding where the external score is clearly below
  CV.
- **Synovitis is constant.** Every unit predicts exactly 0.5 for every Study: the untrained Finding
  query gives a logit of exactly 0. On the leaderboard that column scores 0.5, which costs about
  0.03 of the 12-Finding macro AUC against a column at ~0.85.
- **Fold 3 stalled.** Its train loss sat at ~0.52 through epochs 0–2, while fold 0's was already
  ~0.47 in epoch 1. It never caught up: 0.479 at epoch 9, against 0.338–0.389 in the other folds.
  The train sets of any two folds share 75 % of their Studies, so this is not a harder fold but an
  optimisation stall: no NaN, no loss spike, just a plateau. 010 shows whether such stalls come
  from the seed.
- **Time**: 62 min for fold 0 (~366 s per epoch, 10.3 Studies/s), then 72–80 min per fold for folds
  1–4, at 8.1 Studies/s in the progress lines, with data wait still 2–3 %. The GPUs slowed, not the
  loader (another user's load or clocks; not investigated). Peak memory 9.0 GiB, ~3.3 CPU cores.
- **Submission**: `scripts/build_bundle.py --experiment 009-baseline` (at `c513a5d`; 5 units, 611 MB,
  zip 568 MB). `notebooks/submission.ipynb` ran headless on the Raw Data sample (`RSNA_ENV=raw-sample`,
  `CUDA_VISIBLE_DEVICES=3`): 3 Studies, 0 fallbacks, 557 Slices in 15.6 s wall, model 11.0 s (9.75 s
  of it the first Study's warm-up). `validate-submission` passes all five checks. Synovitis is the
  only constant column. Nothing uploaded.

## Synovitis proxy (milestone 7 ticket 01, 2026-10-07)

`predict.proxies: {Synovitis: Effusion}` was added to the config after the run. The section is
report-only: the external check and the Submission predict Synovitis with the Effusion
probability (`rsna.train.proxies`). Rerunning the same command (`--device cpu`) trained nothing and
only re-reported from the existing `external.parquet` files. On the 58 Labelled Studies:

| | Synovitis | macro (12) | macro (11, without Synovitis) |
|---|---|---|---|
| untrained head (constant 0.5) | 0.500 | 0.835 | 0.865 |
| **Effusion as proxy** | **0.761** | **0.857** | 0.865 |

The other 11 Findings are unchanged, to the digit. Effusion was chosen before scoring, not picked
from several candidates on these 58 Studies. The proxy goes into the `009-baseline` Submission
(ticket 02). A real Synovitis signal (ticket 05) has to beat 0.761, not 0.5.

Bundle: `scripts/build_bundle.py --experiment 009-baseline` from a clean checkout of `075ff01`
(marker `proxies: {Synovitis: Effusion}`; 5 units, 611 MB, zip 568 MB). It refuses a run whose
experiment config's proxies differ from those it was reported with. The notebook ran headless on
the Raw Data sample (`CUDA_VISIBLE_DEVICES=3`): 3 Studies, 0 fallbacks, 557 Slices in 15.7 s wall,
model 11.1 s. `validate-submission` passes all five checks. No column is constant now, and
Synovitis equals Effusion in every row. Nothing uploaded: ticket 02 submits this bundle.

## Submission (milestone 7 ticket 02)

The first candidate through `scripts/submit.py` (`.claude/skills/submit-candidate/`), the bundle
above unchanged. Dry run in the Training Container (2026-10-08): all three datasets to upload (no
upload recorded yet: code 0.2 MB, wheels 5.3 MB, checkpoints 568 MB), the notebook at `075ff01`,
description `009-baseline @075ff01, proxies Synovitis<-Effusion`. Run by the developer on the host
on 2026-10-08, 13:55–14:00 local time (11:55–12:00 UTC).

| | |
|---|---|
| Scripted submission accepted | yes: `competition_submit_code` accepted it, no clicks needed |
| Notebook version, its run on the placeholder (push to end) | `rsna-knee-submission` v2, 182 s |
| **Public LB (macro AUC, 12 Findings)** | **0.871** |
| Kaggle wall time of the scoring rerun | not recorded: submitted 12:00 UTC, complete when next checked; the exact time is on the Submissions page |
| Fallbacks in the placeholder run | not read |

**Public LB 0.871** sits between the external check without the proxy (0.835) and with it (0.857
over 12 Findings), and above Derived-Label CV (0.802). This is the score every later candidate
must beat on public LB (ADR-0011).

## Conclusion

Keep as the milestone 5 baseline: CV 0.802 on Derived Labels v0, external check 0.835 over 12
Findings (0.865 over 11). For milestone 7, in order of expected gain:

1. **Synovitis gets a signal**, from Derived Labels v1 (if it can label Synovitis), from the Labelled
   Studies, or from a proxy such as the Effusion column. A constant column costs ~0.03.
2. **Fix the stall.** Fold 3's stall left one ensemble member at 0.68 externally. Ideas: a longer
   warm-up, a lower head learning rate, or simply retraining a unit whose train loss lags. 010's
   spread says how often it happens.
3. Judge ablations on the external check as well as CV, against 010's noise floor.
