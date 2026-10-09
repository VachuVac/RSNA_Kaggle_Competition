# 012 — Synovitis trained from Derived Labels

**Date**: 2026-10-09 (config, smoke test)  **Config**: `configs/exp/012-synovitis-derived.yaml` (011 with `data.targets: derived-v0-synovitis`, no proxy)  **Commit**: pending (the run's `history.json`)

Milestone 7 ticket 05. The parent is `011-longer-training` (note 011), the recipe kept by ticket 04.

## Question

Does a Synovitis head trained on Derived Labels rank the 58 held-out Labelled Studies better than
the Effusion proxy (external Synovitis AUC 0.761 in 009 and 011), and does the external macro over
12 beat 011's 0.885 (with the proxy)?

Why it might: Synovitis is the one Finding with no training signal. `derived-v0` gave it weight 0
on every Report-only Study from the dev split (κ 0.14–0.31 over five runs; about half the annotated
positives are not mentioned in the Report, so `not mentioned` → 0 is often wrong). The locked split
then read κ 0.64 (note 008), so the dev verdict may have been the split's noise. Why it might not:
Report-only prevalence under the mapping is 0.181 against 0.466 annotated, so the labels are
under-positive; a head trained on them may still rank well, which is all AUC asks.

## Setup

What differs from 011, nothing else:

| | 011-longer-training | 012 |
|---|---|---|
| `data.targets` | `derived-v0` | **`derived-v0-synovitis`** |
| `predict.proxies` | `{Synovitis: Effusion}` | **none** (the external check scores the trained head) |

**`derived-v0-synovitis`** (`configs/labels/derived-v0-synovitis.yaml`, `statuses: derived-v0`)
maps `derived-v0`'s Report Status table with the same mapping and `weight_zero: []`: no LLM rerun.
Written with `scripts/write_derived_targets.py --config configs/labels/derived-v0-synovitis.yaml`;
its comparison with `derived-v0`:

| column | Studies |
|---|---|
| source | 4349 (`derived:derived-v0` → `derived:derived-v0-synovitis`, the version's name) |
| Synovitis weight | 4257 (0 → 1; the other 92 Report-only Studies are `uncertain` or failed, still 0) |

Every value column and every other weight is identical, and the 58 Labelled Studies are unchanged.
Synovitis on Report-only Studies: 97.9 % weighted, 18.1 % positive (Labelled: 46.6 %).

Fold validation now scores Synovitis too, so the CV is over 12 Findings on another Training Target
version: **it does not compare with 011's** (ADR-0011). The external check decides.

Run through the queue on GPUs 1–3 (`configs/queue/main.yaml`, after the finished 011 job):

```
python scripts/run_queue.py        # Windows host, Prep Env; .claude/skills/run-queue/
```

Expected ~8.5 h (011: 8 h 33 min).

Smoke test (2026-10-09, inside the container): the same config under a scratch id with `--limit 8
--epochs 1 --gpus 1,2,3`, from `D:` (RAM Cache empty): all 5 units, Synovitis scored in fold
validation and in the external check (no longer skipped), report with `proxies: {}`, exit 0,
8.4 GiB peak. Leftover artefacts (git-ignored): `checkpoints/912-synovitis-derived-smoke/`,
`logs/912-synovitis-derived-smoke.log`.

Decision rule, fixed before the run:

- Compare, on the same 58 Studies: Synovitis trained (012's report) against the Effusion proxy
  (011: 0.761; and 012's own Effusion, by re-reporting 012 with `predict.proxies: {Synovitis:
  Effusion}`, which needs no training). With ~27 annotated positives this one-Finding AUC is noisy;
  the comparison is read as a direction, not a test.
- The external check cannot separate 012 from 011 on the macro: one model's external macro over 12
  ranges ~0.06 over seeds (note 010), ~0.027 for a 5-unit mean, while trained Synovitis can add at
  most (1 − 0.761) / 12 ≈ 0.02. So, as for every finished candidate (ADR-0011), the public LB
  decides:
  - **Submit** 012 with its trained Synovitis head (submit-candidate, through ticket 02) if trained
    Synovitis beats the proxy's 0.761 and the external macro over 12 is not below 011's 0.885 by
    more than ~0.027. Record the public LB against 011's.
  - Otherwise discard 012: `derived-v0`'s weight 0 and the proxy stay.

## Results

Pending.

## Conclusion

Pending.
