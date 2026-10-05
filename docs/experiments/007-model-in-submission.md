# 007 — The model in the Submission

**Date**: 2026-10-05  **Config**: none (`notebooks/submission.ipynb` with the `006-smoke-3gpu` checkpoints)  **Commit**: the one that adds this note

Not an experiment: milestone 5 ticket 14 (spec stories 70, 76–77). The fold ensemble
(`rsna.infer.ensemble.FoldEnsemble`) replaces the constant predictor in the Submission notebook. It
loads the `best` model of every run unit from a third bundle dataset, `rsna-knee-checkpoints`. That
dataset comes from `scripts/build_bundle.py --experiment <id>` (`rsna.infer.bundle.build_checkpoints_bundle`).
Each Study is predicted as training evaluates one: the evaluation Series choice, uniform K positions,
no augmentation and `to_model_input`. The models run under fp16 autocast and the folds' probabilities
are averaged. A Study with no usable Series still gets the Labelled prevalence. Nothing is submitted:
the smoke checkpoints were trained on 46 Studies per fold.

## Question

1. Does inference reproduce the training code's evaluation predictions (fp16 eager vs bf16 compiled)?
2. Does the notebook run headless on the Raw Data sample with the ensemble and write a valid Submission?
3. What does the model cost per Study, and do several GPUs help?

## Results (Training Container, A5000s)

- **Agreement with training** (`tests/test_ensemble.py`, slow test): each unit's `best` model was run
  on the Cache arrays of every validation Study of its fold (58 Studies, 12 Findings each). The
  largest difference from the run's `predictions/epoch-NNN.parquet` for that epoch was **0.00097**.
  The test's bound is 0.005.
- **Notebook** on the Raw Data sample (`RSNA_ENV=raw-sample`, `CUDA_VISIBLE_DEVICES=0,1` to stand in
  for Kaggle's T4 ×2): 3 Studies, 15 Series, 557 Slices, 0 fallbacks, 21.8 s wall.
  `validate-submission` passes all five checks. Check 4 (not degenerate) now passes: all 12 columns vary.
- **Checkpoints dataset**: 5 units, 611 MB (fp32 weights and the merged config; no optimizer
  state); the zip is 568 MB.
- **Model time per Study** (5 units, 5 Series per Study, 120 images):

  | devices | first Study (warm-up) | later Studies |
  |---|---|---|
  | 1 GPU | ~9 s | 0.65 s |
  | 2 GPUs (folds 3 + 2) | ~9 s | 0.41 s |

  Each device runs its models in its own long-lived thread. A shared thread pool let a different
  thread pick up a device. Every new (thread, device) pair repeated the ~8 s cuDNN/cuBLAS warm-up:
  the third Study took 8.2 s instead of 0.4 s.
- **Overlap**: `predict_submission` keeps up to 4 Series per worker in flight. The worker processes
  go on decoding while the main process runs the ensemble, so the GPU time hides behind decoding.
  The Kaggle placeholder run (note 004) estimated ~65 min of decode for the hidden test set. Even at
  a T4's ~2–3× slower fp16, ~1 s per Study is ~22 min of model time for ~1300 Studies, inside that.

## Kaggle steps (delta to note 004)

1. In the Training Container: `python scripts/build_bundle.py --experiment <experiment id>`. It
   also writes `bundle/rsna-knee-checkpoints.zip`. It refuses checkpoints trained on another Cache
   version than the code bundle's.
2. Upload `rsna-knee-checkpoints.zip` as a third private dataset (as in note 004 step 2). Upload new
   versions of `rsna-knee-code` too, since the code changed.
3. Attach all three to the notebook, with GPU T4 ×2 and internet off. The notebook fails loudly
   without a GPU or without the checkpoints dataset.

## Conclusion

The model path to a Submission works and matches training. Open items: a timed Kaggle run with real
checkpoints (the T4 speed is still an estimate); fp16 weights to halve the dataset if upload size
matters; `torch.compile` at inference only if the model time ever exceeds the decode time.
