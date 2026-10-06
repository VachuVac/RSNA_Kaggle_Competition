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

_Pending: the run started 2026-10-06 13:25 UTC._

## Conclusion

_Pending._
