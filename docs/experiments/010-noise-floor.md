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

One segment, 19:38–23:49 UTC (4 h 11 min), exit 0, started right after 009 on the same 3 GPUs.

| Seed | fold-0 macro AUC (CV, 11) | final train loss | external check alone (12 / 11) |
|---|---|---|---|
| 0 | 0.8366 | 0.338 | 0.840 / 0.871 |
| 1 | 0.8074 | 0.389 | 0.781 / 0.807 |
| 2 | 0.8168 | 0.371 | 0.809 / 0.837 |
| **spread** | **mean 0.8203, sample std 0.0149, range 0.0292** | | range 0.059 / 0.064 |
| Public LB | not submitted | | |

The mean of the three on the external check is 0.832 over 12 Findings.

- **Seed 0 reproduces 009's fold 0 bit for bit** (the same OOF, max difference 0.0, the same loss
  every epoch), although `deterministic: false`. On this machine and code, the training seed is the
  only source of variation, so a rerun of the same config is not a second sample.
- **The spread follows the train loss.** The worse the seed, the slower its loss fell: in epoch 1,
  seed 0 was at ~0.48 and seeds 1–2 at ~0.505, and the order still holds at epoch 9. Fold 3 of 009
  (0.479 at epoch 9, CV 0.693) is the far end of the same pattern. The model is still improving at
  epoch 9 in every unit (best = last epoch), so 10 epochs at these learning rates under-train it.
- **The external check is noisier than CV**: its range across seeds is twice CV's. 58 Studies give
  each Finding 9–35 positives.
- **Time**: 81–85 min per unit (481–511 s per epoch, 7.3–8.2 Studies/s), slower than 009's fold 0
  (62 min) with data wait still 2–3 %: the GPUs ran slower, as in 009's later folds.

## Conclusion

**Noise floor for milestone 7: fold-0 macro AUC moves by std ~0.015 and range ~0.03 under the seed
alone.** A single-fold ablation must beat the baseline by more than ~0.03 on fold 0 to count. Below
that, run it on 3 seeds, or on all 5 folds, where the mean over 5 folds has a std of roughly
0.015/√5 ≈ 0.007 from seed noise, assuming the folds vary independently. Treat external-check
differences under ~0.06 for one model as noise.

The train-loss link points at under-training and slow starts. More epochs, or a warm-up or
learning-rate change, may raise the mean and shrink the spread at once. That is the first
milestone 7 experiment, judged against this floor.
