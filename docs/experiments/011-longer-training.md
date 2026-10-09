# 011 — Longer training: 15 epochs, 2 warm-up epochs

**Date**: 2026-10-08 (run), 2026-10-09 (report)  **Config**: `configs/exp/011-longer-training.yaml` (009 with `train.epochs: 15`, `train.warmup_epochs: 2`)  **Commit**: `8420e62` (clean, every unit's `history.json`)

Milestone 7 ticket 04. The parent is `009-baseline` (note 009), judged against the noise floor of
note 010.

## Question

Does longer training raise the 5-fold Derived-Label CV of `009-baseline` (0.802) by more than the
noise floor, and does a longer warm-up remove fold-3-style stalls?

Why it should help: every unit of 009 and 010 was still improving at its last epoch, the seed
spread follows how fast the train loss falls (note 010), and fold 3 of 009 sat at a train loss of
~0.52 for its first three epochs and never caught up (CV 0.693). Under cosine decay to 0, "best is
the last epoch" is expected anyway, so the train-loss curves are the evidence of under-training, not
the `best` epoch.

The two changes are combined on purpose: with 10 days left, gain matters more than knowing which
change helped. If the run loses, split them.

## Setup

What differs from 009, nothing else:

| | 009-baseline | 011 |
|---|---|---|
| `train.epochs` | 10 | **15** |
| `train.warmup_epochs` | 1 | **2** (linear, then cosine to 0 over the remaining 13) |

Same Training Target version (`derived-v0`), Labelled Studies held out, 5 folds × seed 0,
`cv_seed: 0`, the Synovitis proxy (`predict.proxies: {Synovitis: Effusion}`, report-only) from the
start. The total step count grows by 1.5×, so the cosine tail is longer at the same peak learning
rates.

Run through the queue on GPUs 1–3 (`configs/queue/main.yaml`, ADR-0012):

```
python scripts/run_queue.py        # Windows host, Prep Env; .claude/skills/run-queue/
```

Expected ~9–10 h (009: 6 h 12 min for 10 epochs; ~60–80 min per 10-epoch unit).

Smoke test (2026-10-08, inside the container): the same config under a scratch id with `--limit 8
--epochs 1 --gpus 1,2,3`, from `D:` (RAM Cache empty): all 5 units, report with the external check
and the proxy, exit 0, 7.5 GiB peak.

Decision rule, fixed before the run:

- **Keep** if the 5-fold CV mean beats 0.802 by more than the noise floor: the 5-fold mean has a
  std of ~0.007 from seed noise (note 010), so CV ≥ ~0.809.
- Report any fold-3-style stall: a unit whose train loss plateaus for several epochs at the start,
  or ends well above the others.
- If kept: bundle with the Synovitis proxy, validate, submit through ticket 02, record the public LB.

## Results

One segment per unit, no stop: 09:56–18:30 UTC on 2026-10-08 (8 h 33 min) through the run queue on
GPUs 1–3, exit "queue finished: 1 jobs". Report re-read on 2026-10-09 by rerunning the training
command with `--device cpu` (every unit finished, so it only re-reports). CV is each unit's OOF (the
last epoch); the external check uses each unit's `best` epoch, as the bundle does. Fold-validation
macro AUC on Derived Labels v0, 11 Findings (Synovitis skipped in every fold):

| Fold | macro AUC (CV, 11) | 009 | best epoch (AUC) | final train loss (009) | external, this unit alone (12 / with proxy) |
|---|---|---|---|---|---|
| 0 | 0.8384 | 0.8366 | 13 (0.8388) | 0.309 (0.338–0.389) | 0.822 / 0.843 |
| 1 | 0.8480 | 0.8355 | 13 (0.8482) | 0.277 | 0.848 / 0.867 |
| 2 | 0.8508 | 0.7975 | 11 (0.8516) | 0.277 | 0.839 / 0.863 |
| 3 | 0.8482 | 0.6933 | 14 (0.8482) | 0.294 (0.479) | 0.850 / 0.868 |
| 4 | 0.8571 | 0.8471 | 12 (0.8575) | 0.288 | 0.853 / 0.876 |
| **CV mean** | **0.8485** | **0.8020** | | | |
| **External check, 5 units (12 / 11 / 12 with proxy)** | **0.863 / 0.896 / 0.885** | 0.835 / 0.865 / 0.857 | | | |
| Public LB | **0.900** (bundle `38dab8e`, notebook version 3) | 0.871 | | | |

Per Finding, CV mean over the 5 folds (Derived Labels) and the external check (mean of the five
`best` models on the 58 held-out Labelled Studies, against the annotations), beside 009:

| Finding | CV | 009 CV | external (58) | 009 external |
|---|---|---|---|---|
| ACL | 0.867 | 0.805 | 0.973 | 0.931 |
| MCL | 0.768 | 0.742 | 0.698 | 0.655 |
| Medial Meniscus | 0.892 | 0.827 | 0.929 | 0.895 |
| Lateral Meniscus | 0.795 | 0.733 | 0.825 | 0.735 |
| Medial OA | 0.874 | 0.845 | 0.981 | 0.989 |
| Lateral OA | 0.834 | 0.798 | 0.880 | 0.845 |
| PF OA | 0.834 | 0.774 | 0.824 | 0.793 |
| Effusion | 0.847 | 0.831 | 0.975 | 0.955 |
| Synovitis | n/a | n/a | 0.500 untrained / 0.761 proxy | 0.500 / 0.761 |
| Baker's | 0.907 | 0.854 | 0.962 | 0.962 |
| Contusion | 0.828 | 0.775 | 0.904 | 0.870 |
| Fracture | 0.889 | 0.839 | 0.901 | 0.886 |
| **macro** | **0.849** (11) | 0.802 | **0.863** (12), 0.896 (11), **0.885** (12, proxy) | 0.835 / 0.865 / 0.857 |

- **CV +0.047** over 009, about 7 times the ~0.007 floor of a 5-fold mean (note 010). Every fold
  gains; folds 0, 1 and 4 (no stall in 009) gain 0.002–0.013, so most of the mean comes from folds
  2 and 3. Every Finding gains on CV; externally, every Finding but Medial OA (0.989 → 0.981, one
  pair of Studies) gains or is unchanged. MCL stays the weakest externally (0.698).
- **No stall.** Fold 3's train loss ran 0.555 / 0.491 / 0.474 over epochs 0–2, the same as fold 4
  (0.555 / 0.501 / 0.474); in 009 it sat at ~0.52 for three epochs. All final train losses lie in
  0.277–0.309, against 0.338–0.479 in 009. Fold 3 is now an ordinary ensemble member (external
  0.850 alone, was 0.664). Whether the 2-epoch warm-up or the seed path removed the stall is not
  separable from one run.
- **Plateau from about epoch 10–11.** Mean fold-validation AUC is 0.846 at epoch 10 and 0.849 at
  epoch 14; per fold the gain over the last four epochs is 0.0005–0.0047, and the `best` epoch beats
  the last by at most 0.0008 in four folds. More epochs at this learning-rate schedule are unlikely
  to pay; 12 epochs would give nearly the same CV in 80 % of the time.
- **Time**: 8 h 33 min for 15 epochs × 5 folds. ~490 s per epoch in folds 0–1 (596 s for the first
  epoch) and ~364 s in folds 2–4, i.e. 10.3–10.5 Studies/s; fold 4's last epochs slowed to
  383–491 s (7.5 Studies/s, data wait 2 %), the GPUs again, as in 009. GPU memory 9.0 GiB peak in
  most progress lines, 10.2 GiB at most; ~3.4 CPU cores.

## Submission

Bundle: `scripts/build_bundle.py --experiment 011-longer-training` from a clean worktree of `38dab8e`
(the shared checkout had another agent's uncommitted `src/` changes; marker `proxies: {Synovitis:
Effusion}`; 5 units, `best` epochs 13 / 13 / 11 / 14 / 12, 611 MB, zip 568 MB). The notebook ran
headless on the Raw Data sample (`RSNA_ENV=raw-sample`, `CUDA_VISIBLE_DEVICES=3`): 3 Studies,
0 fallbacks, 557 Slices in 16.6 s wall, model 11.9 s. `validate-submission` passes all five checks;
no column is constant, Synovitis equals Effusion in every row. Dry run (`scripts/submit.py
--dry-run --profile container`): code and checkpoints to upload, wheels unchanged, notebook at
`38dab8e`, description `011-longer-training @38dab8e, proxies Synovitis<-Effusion`. Submitted by
the developer on the host on 2026-10-09 (notebook version 3, 212 s on the placeholder, accepted):
**public LB 0.900**, against 009's 0.871 (+0.029).

## Conclusion

**Keep.** CV 0.849 against 0.802 (bar ~0.809), external check 0.885 over 12 Findings with the
Synovitis proxy against 0.857. `011-longer-training` replaces `009-baseline` as the recipe that later
changes are measured against (15 epochs, 2 warm-up). It is bundled with the proxy and submitted
through `scripts/submit.py`: **public LB 0.900** against 009's 0.871, so it is the leading candidate
(ADR-0011). The LB gain (+0.029) agrees in direction with the external check (+0.028 with proxy).

Next: the plateau says the remaining gain is not in more epochs. Synovitis (ticket 05), MCL and the
backbone are the next levers.
