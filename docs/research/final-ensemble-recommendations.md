# Research: four recommendations for the final ensemble, checked against the evidence

Date: 2026-10-11 (~12:00 UTC). Scope: re-check Q1–Q4 (freeze date, DINOv3 retry, ensemble shape, Synovitis) against the repo's code, configs, logs and notes, and timm 1.0.26's source. Nothing was trained. The only computation was a CPU forward of the three encoder checkpoints in `weights/` on synthetic images.

## Q2 — Why 014 (DINOv3 ConvNeXt-T) did not train

Evidence:
- **The weights load strictly and in full.** `build_model` loads the file through `pretrained_cfg_overlay` (`src/rsna/models/study_model.py:164-180`). For `convnext_tiny.dinov3_lvd1689m` the pretrained cfg has `num_classes=0` (`timm/models/convnext.py:1113-1118`), and the model is built with `num_classes=0`. So `load_pretrained` keeps `strict=True` (`timm/models/_builder.py:158, 266-271`) and would raise on any missing or unexpected key. `checkpoint_filter_fn` passes a timm-format dict through unchanged (`convnext.py:654-655`). Every run logs only "Loaded … from checkpoint", with no warnings (`logs/914-convnext-dinov3-smoke.log`, 13:23:50; `logs/014-convnext-dinov3.log`, 01:06:31; `logs/996-dinov3-repro.log`). This rules out a silent random init.
- **Normalisation matches.** The DINOv3 cfg uses `IMAGENET_DEFAULT_MEAN/STD` (`convnext.py:708-716`, `timm/data/constants.py:3-4`). The repo uses their RGB average, 0.449 / 0.226 (`src/rsna/train/inputs.py:16-19`), the same as for 011's checkpoint.
- **The features are healthy on CPU** (synthetic grey 256² inputs, normalised as in training). Feature norm is 51.6 for DINOv3 and 45.2 for in12k. Per-dimension spread is 0.46 vs 0.37, and mean pairwise cosine is 0.93 vs 0.95. Neither checkpoint has an outlier channel (the largest dimension is about 6× the median in both). The bf16 relative error is 0.027 vs 0.015. Nothing in the encoder is degenerate.
- **One measurable difference: smaller weights.** Mean |w| is about 2× smaller in DINOv3 (stem 0.007 vs 0.015; a stage-2 fc1 0.012 vs 0.020), and early activations are small (stage-0/1 maximum 1.2/3.1 vs 17/63). AdamW takes steps of about the same size at `lr_encoder` 5e-5 for both checkpoints, with one optimizer group for the whole encoder and no layer decay (`src/rsna/train/run.py:731-737`, `configs/base.yaml:50-52`). Relative to the weights, those steps are about 2× larger for DINOv3.
- **How it failed.** Epoch-0 train loss was equal to 011's (0.5615 vs 0.5607), so the head learned prevalence. Fold-validation AUC, however, was 0.53 vs 0.65. Train loss then stayed at 0.49–0.52, where 011 reached 0.28–0.31 (`logs/014-convnext-dinov3.log` epoch lines vs `logs/011-longer-training.log`). This is underfitting, not the overfitting that `docs/research/backbones.md:124` warned about.

Verdict: **kept**, with a sharper record. Loading and input bugs are excluded. An effective learning rate about 2× too high for this checkpoint is a plausible cause but **unverified**. The cheap test would be a 4-epoch fold-0 probe at `lr_encoder` 1e-5 (~40 min on GPUs 1–3 at ~500 s/epoch plus compile; read epoch-3 AUC against 011's 0.759). A full retry costs ~10.5 h of the 3 GPUs. Even if it trained, the prior is a null: 013 tied 011 (CV 0.848 vs 0.849), note 014 itself expected a null (`docs/experiments/014-convnext-dinov3.md:17`), and the forum's DINOv3 reports are negative (`docs/research/backbone-starting-point.md:39`). Close ticket 07.

## Q3 — Shape of the final ensemble

Evidence:
- **Training time.** A unit takes ~2.06 h at ~490 s/epoch (012 in all folds: `docs/experiments/012-synovitis-derived.md:76`) and ~1.55 h at ~364 s/epoch (011 folds 2–4: `011-longer-training.md:107`). That gives 5 units ≈ 8.5–10.5 h, 10 units ≈ 17–21 h, 15 units ≈ 26–31 h. Turning the hold-out off adds about 46 Studies per unit (~1 %), which is negligible.
- **Code support.** Units are folds × seeds (`run.py:329`). With the hold-out off, the Labelled Studies get folds and are trained and validated like any other Study (`run.py:580-588`). The report's external check then scores the units' **OOF on the 58 Labelled Studies** against the annotations, with proxies (`run.py:14-18, 505-507`). With 2 seeds it also reports the seed spread per fold (`run.py:19`). So the 58 do get an out-of-fold check: one fold's model(s) per Study, not a 5-model mean. There is **no full-data (no-validation) mode**: every unit validates on its fold.
- **Inference.** Measured on A5000s only: 0.41 s/Study for 5 units on 2 GPUs (`docs/experiments/007-model-in-submission.md:31-37`). The T4 figure (~1 s/Study for 5 units, ~22 min for ~1300 Studies) is an estimate (`007:43-44`). Decode is ~65 min, also estimated from 557 Slices, and overlaps the model (`004-kaggle-placeholder-run.md:137-140`). Kaggle notebook runs exist only for the 3-Study placeholder: 182 s and 212 s (`logs/submit.log`, 2026-10-08 14:00:05 and 2026-10-09 11:19:11). **The hidden-test scoring time is recorded nowhere** (`009-baseline.md:129`). It is shown on Kaggle's Submissions page for 011 (5 units). On the estimates, 15 units come to ~65 min of model time against the ~5 h budget.
- **Noise.** One model's fold-0 macro varied by seed with std 0.015 (`010-noise-floor.md:51-54`), but under the stalling 10-epoch recipe. 011's per-fold spread is unmeasured. Folds are not optional in a fold ensemble, and seeds add ensemble members. In 011, `best` was within 0.0008 of the last epoch (`011-longer-training.md:103-105`), so a fixed 15-epoch full-data model is safe, but that mode needs new code.

Verdict: **kept**: 5 folds × 2 seeds, hold-out off, about 20 h. One change: before the 3rd seed, read 011's measured scoring time on the Submissions page and scale it by the unit count. Do not write a full-data mode this late.

## Q4 — Synovitis in the final ensemble

Evidence:
- About **27 of the 58** Labelled Studies are positive (46.6 %; `008-derived-labels-v0.md:111`, `012-synovitis-derived.md:40`).
- `derived-v0` gives Synovitis weight 0 on every Report-only Study (`configs/labels/derived-v0.yaml:23`). Labelled Studies keep their annotation at weight 1 (`src/rsna/preprocess/report_status.py:235-272`). With the hold-out off, the head therefore trains on ~46 Studies per unit.
- 012's head was trained on 4 257 Derived Labels and still lost to the proxy, 0.737 vs 0.761 (`012-synovitis-derived.md:112`). A head trained on 46 Studies is unlikely to do better.
- `predict.proxies` maps one Finding to one Finding (`src/rsna/train/proxies.py:17-30`), so an average needs code. A changed proxy re-reports a finished run without training (`configs/base.yaml:33-35`).

Verdict: **kept**: ship the Effusion proxy. It is wrong that there is no check of this: re-reporting the final run with and without the proxy compares the trained head with Effusion on the 58 OOF Studies at no GPU cost. With ~27 positives this is noisy, so switch only on a large margin (≳ 0.05). Do not build averaging.

## Q1 — Freeze today?

Evidence:
- **The GPUs are idle now.** The queue stopped 014 at 10:01:56 UTC (`logs/014-convnext-dinov3.log`), and the queue is empty after it (`logs/queue-main.log`, last line).
- **Ensemble started now:** 10 units finish around 10-12 06:00–09:00 UTC, and a 3rd seed around 10-12 evening. That leaves ~6 days (~150 h of the 3 GPUs, ~14 five-fold runs) before 10-18.
- **Ensemble started on 10-18 instead:** done by about 10-19 09:00 (3rd seed ~10-19 20:00), which still fits before 10-21 with slack. The calendar therefore does not force a freeze today.
- **Candidates with evidence are scarce:**
  - The weak Findings are MCL 0.698, Lateral Meniscus 0.825 and PF OA 0.824 (`011-longer-training.md`, per-Finding table).
  - PF OA's lever, ticket 06, is shelved: no LLM weights, no label image, ~38 GB of `D:` needed (`.scratch/milestone-7-to-final/issues/06-pf-oa-labels.md:7`).
  - More epochs are at a plateau (`011:103`).
  - The two backbone swaps gave a null and a failure.
  - The research shortlist's CoAtNet uses BatchNorm (`timm/models/maxxvit.py:1279`). That breaks the model's no-batch-statistics assumption behind padded encoder chunks (`study_model.py:7-13`), so it is a code change, not a config change.
  - DINOv2 ViT-S is the most-used public encoder (`backbone-starting-point.md:10`), but every report of it is uncontrolled.

Verdict: **changed in part.** Start the final ensemble now, since it is insurance on idle GPUs. The reason is not the calendar. The cap of "at most one more experiment" is not supported by the calendar either: the binding limit is the shortage of evidence-backed ideas. Keep 10-18 as the last date to start retraining a winner (~20 h). Treat any experiment as an ensemble *member* candidate, judged on CV plus the public LB.

## Summary

| Q | Recommendation | Verdict | Key evidence |
|---|---|---|---|
| Q1 | Freeze on 011 today; at most one more experiment | **Changed in part**: start the ensemble now; no 1-experiment cap; 10-18 stays the cutoff for retraining a winner | GPUs idle since 10:01 UTC; 20 h ensemble leaves ~150 GPU-h before 10-18 |
| Q2 | No DINOv3 retry; close 07 | **Kept**: weights strict-loaded, normalisation matches; ~2× smaller weights make the LR plausible but unverified; probe ~40 min, retry ~10.5 h | `_builder.py:266-271`, `convnext.py:1113`, CPU feature check |
| Q3 | 5 folds × 2 seeds, hold-out off; 3rd seed if inference allows | **Kept**: ~17–21 h; OOF on the 58 still scored; no full-data mode; read 011's real scoring time first | `run.py:14-18, 329, 580-588`; `009-baseline.md:129` |
| Q4 | Keep the Effusion proxy | **Kept**: 46-Study head unlikely to beat it (012 lost with 4 257); with/without proxy compared on OOF for free | `012:112`, `proxies.py`, `derived-v0.yaml:23` |
