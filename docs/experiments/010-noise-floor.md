# 010 — Noise floor: fold 0 under 3 seeds

**Date**: 2026-10-06  **Config**: `configs/exp/010-noise-floor.yaml` (009 on `folds: [0]`, `seeds: [0, 1, 2]`)  **Commit**: `dacd11c`

Milestone 5 ticket 15 (spec stories 47, 66). The baseline's config (note 009), retrained on fold 0
under three seeds.

## Question

How far does fold-0 macro AUC move when only the training seed changes? The spread is the noise
floor that later ablations (milestone 7) must beat before a difference counts.

## Setup

```
python scripts/train.py --config configs/exp/010-noise-floor.yaml   # after 009, same GPUs
```

The seed sets the epoch order, every per-Study draw (Series choice, Slice jitter, augmentation),
and the model's initial head weights and dropout. The folds (`cv_seed: 0`) and the pretrained
encoder stay fixed. `deterministic: false`, so seed 0 here is not bit-identical to 009's fold 0.

## Results

_Pending._

## Conclusion

_Pending._
