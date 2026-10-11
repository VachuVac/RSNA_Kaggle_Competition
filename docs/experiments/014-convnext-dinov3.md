# 014 — DINOv3 ConvNeXt-T Slice encoder

**Date**: 2026-10-09 (config, queued), 2026-10-11 (run, stopped; results)  **Config**: `configs/exp/014-convnext-dinov3.yaml` (011 with `model.encoder: convnext_tiny.dinov3_lvd1689m`)  **Commit**: `c0c2ecd` (queued; the run's `history.json` names its commit)

Milestone 7 ticket 07, backbone A/B arm 2 of 2 (arm 1: note 013). The parent is `011-longer-training`
(note 011), the recipe kept by ticket 04.

## Question

Does the DINOv3 ConvNeXt-T checkpoint (the same architecture as 011's, distilled from DINOv3 on
LVD-1689M) beat 011 by more than the noise floor: CV ≥ ~0.856 (011's 0.849 + the ~0.007 floor of a
5-fold mean, note 010)? Externally, does it lift MCL (0.698 in 011) and Lateral Meniscus (0.825)?

Why it might: self-supervised features without ImageNet label bias; RSNA 2025 aneurysm 8th place
used 2.5D DINOv3 ConvNeXt-B (`docs/research/backbone-starting-point.md` §2.4, §3.3). Why it might
not: DINOv3's medical advantage is reported at 512 px, a tie at 224 (we train at 256), and two
uncontrolled forum reports here found DINOv3 below DINOv2. Expect a null.

## Setup

What differs from 011, nothing else:

| | 011-longer-training | 014 |
|---|---|---|
| `model.encoder` | `convnext_tiny.in12k_ft_in1k` | **`convnext_tiny.dinov3_lvd1689m`** (27.8 M encoder parameters, 768 features; DINOv3 Licence) |

The research note suggested a lower encoder learning rate for DINOv3 (`backbones.md` Open question
4). It is not taken: one change per arm, so the A/B reads the checkpoint alone; a lower LR is a
follow-up only if 014 is close to the bar. `pretrained_cfg` mean/std are ImageNet's, as in
`rsna.train.inputs`, so the inputs are unchanged. Weights fetched 2026-10-09 into
`weights/convnext_tiny.dinov3_lvd1689m.safetensors` (`scripts/fetch_weights.py`).

Run through the queue on GPUs 1–3 after 013; its smoke copy `914-convnext-dinov3-smoke` (`--limit 8
--epochs 1`) runs with 913's before both long runs. Expected ~8.5 h (same architecture and speed as 011's 8 h 33 min).
Fit check: as in note 013, not run before queueing (no CUDA context in the development container
while a queue job trains); the 914 queue job is the fit check.

Decision rule, fixed before the run:

- **Keep** if CV ≥ ~0.856. Then submit through ticket 02 (fp16 inference checked against fp32 on
  OOF), measure inference time per Study, and ship the DINOv3 Licence Agreement text in the
  checkpoints dataset (research note §5).
- If both 013 and 014 clear the bar, the higher CV goes to submission first.
- Otherwise discard as the single model; ensemble use is ticket 08's call.

## Results

Through the run queue on GPUs 1–3 from 01:06 UTC on 2026-10-11; **stopped** by the developer
(`STOP`) at 10:01 UTC in fold 4, epoch 3, step 224, because it was not learning. ~500 s per epoch.
Last-epoch fold-validation macro AUC on `derived-v0`, 11 Findings, from `logs/014-convnext-dinov3.log`:

| Fold | macro AUC (epoch 14) | final train loss | 011 (AUC / loss) |
|---|---|---|---|
| 0 | 0.6627 | 0.4926 | 0.8384 / 0.309 |
| 1 | 0.5551 | 0.5172 | 0.8480 / 0.277 |
| 2 | 0.6455 | 0.4886 | 0.8508 / 0.277 |
| 3 | 0.5679 | 0.5158 | 0.8482 / 0.294 |
| 4 | stopped at epoch 3 (0.536 at epoch 1) | | 0.8571 / 0.288 |

In every fold the train loss fell to ~0.52 in the first epoch (011: 0.51) and then barely moved,
which is roughly what predicting the prevalence of each Finding gives; fold-validation AUC stayed at 0.53–0.66.

What was excluded (`docs/research/final-ensemble-recommendations.md`, Q2): the weights load with
timm's strict loading and no warnings, so this is not a silent random init, and the checkpoint's
ImageNet mean/std match the inputs. One difference was found: the DINOv3 checkpoint's weights are
about 2× smaller in scale, so the shared `lr_encoder` 5e-5 (no layer decay) acts about 2× larger on
it. That fits the flat loss but is **unverified**.

## Conclusion

**Discard as run: did not train at `lr_encoder` 5e-5; cause unverified.** A probe at `lr_encoder`
1e-5 (`configs/exp/016-dinov3-lr-probe.yaml`: fold 0, 4 epochs) is queued after the final ensemble,
on GPU time that is otherwise idle. It only answers whether the learning rate was the cause; a full
5-fold rerun (~10.5 h) follows only if the probe learns like 011: train loss well below 014's flat ~0.52 and epoch-3
fold-validation AUC near 011's 0.759 (a rough reference: the probe's 4-epoch schedule decays sooner).
The prior is a null: 013 tied 011.
