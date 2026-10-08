# 011 — Longer training: 15 epochs, 2 warm-up epochs

**Date**: 2026-10-08 (queued)  **Config**: `configs/exp/011-longer-training.yaml` (009 with `train.epochs: 15`, `train.warmup_epochs: 2`)  **Commit**: the commit that adds this note; the run records its own in each unit's `history.json`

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

Pending: the run has not started.

| Fold | macro AUC (CV, 11) | 009 | final train loss | per-Finding notes |
|---|---|---|---|---|
| 0 | | 0.8366 | | |
| 1 | | 0.8355 | | |
| 2 | | 0.7975 | | |
| 3 | | 0.6933 | | (009 stalled) |
| 4 | | 0.8471 | | |
| **CV mean** | | **0.8020** | | |
| External check (12 / 11) | | 0.857 / 0.865 (with proxy) | | |
| Public LB | | | | |

Per Finding (CV mean and external check) against 009: to fill in.

Wall time per epoch, GPU memory: to fill in.

## Conclusion

Pending.
