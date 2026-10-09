# 013 — ConvNeXt V2-T Slice encoder

**Date**: 2026-10-09 (config, queued)  **Config**: `configs/exp/013-convnextv2-tiny.yaml` (011 with `model.encoder: convnextv2_tiny.fcmae_ft_in22k_in1k`)  **Commit**: pending (the run's `history.json`)

Milestone 7 ticket 07, backbone A/B arm 1 of 2 (arm 2: note 014). The parent is `011-longer-training`
(note 011), the recipe kept by ticket 04.

## Question

Does the ConvNeXt V2-T checkpoint beat 011's ConvNeXt-T (`in12k_ft_in1k`) by more than the noise
floor: CV ≥ ~0.856 (011's 0.849 + the ~0.007 floor of a 5-fold mean, note 010)? Externally, does it
lift the Findings whose labels look fine but the model does not (MCL 0.698, Lateral Meniscus 0.825
in 011)?

Why it might: FCMAE pretraining and GRN; V2-T is ahead of V1-T `in12k` on all three ImageNet
robustness sets (IN-R 53.3 vs 51.6, Sketch 41.6 vs 40.2, IN-A 39.7 vs 38.1;
`docs/research/backbone-starting-point.md` §3.1). Why it might not: no source shows V2 beating V1 on
medical or small-data tasks, and every controlled backbone swap in this competition measured at or
below the noise floor (same note, §2.2). Expect a null.

## Setup

What differs from 011, nothing else (learning rates, epochs, Targets, proxy, folds all equal):

| | 011-longer-training | 013 |
|---|---|---|
| `model.encoder` | `convnext_tiny.in12k_ft_in1k` | **`convnextv2_tiny.fcmae_ft_in22k_in1k`** (27.9 M encoder parameters, 768 features; CC-BY-NC-4.0) |

Both checkpoints' `pretrained_cfg` mean/std are ImageNet's, which `rsna.train.inputs` already uses,
so the inputs are unchanged. Weights fetched 2026-10-09 into
`weights/convnextv2_tiny.fcmae_ft_in22k_in1k.safetensors` (`scripts/fetch_weights.py`).

Run through the queue on GPUs 1–3 (`configs/queue/main.yaml`, after 012). Both arms' smoke copies,
`913-convnextv2-tiny-smoke` and `914-convnext-dinov3-smoke` (`--limit 8 --epochs 1`, the same config
under a scratch id; a test keeps each equal to its experiment), run first, so either failure stops
the queue before the long runs:

```
python scripts/run_queue.py        # Windows host, Prep Env; .claude/skills/run-queue/
```

Expected ~10–10.5 h: 011 took 8 h 33 min, and compiled V2-T trains 1.24× slower than V1-T per Slice
(research note §4).

**Fit check: not run before queueing.** While a queue job trains, the development container gets no
CUDA context on any GPU (`cuCtxCreate` → `CUDA_ERROR_OUT_OF_MEMORY` on an idle GPU 0, 2026-10-09
09:30 UTC; the 912 smoke test at 07:20, before the job started, ran fine). The 913 queue job is the
fit check (memory, `torch.compile`, exit 0); Studies/s comes from the first progress lines of 013.
On the CPU, both encoders ran forward and backward through the Study model with finite logits.

Decision rule, fixed before the run:

- **Keep** if CV ≥ ~0.856 (11 Findings, `derived-v0`, comparable with 011's). Then, before any
  submission: fp16 predictions against fp32 on OOF (one first-hand fp16 NaN report with V2; T4
  inference must be fp16 and runs eagerly, where V2-T is ~1.8× slower than V1-T), then submit through
  ticket 02 and measure inference time per Study.
- Inference budget, estimated (T4 unmeasured): note 007 measured 0.41 s model time per Study for a
  5-unit ConvNeXt-T ensemble on 2 GPUs; at V2-T's eager 1.8× that is ≤ ~0.75 s, an upper bound since
  the encoder is not the whole step. To be measured on Kaggle if kept.
- Otherwise discard as the single model; whether it earns a place in the final ensemble for
  diversity is ticket 08's call, from its OOF.

## Results

Pending.

## Conclusion

Pending.
