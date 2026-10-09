# 012 — Synovitis trained from Derived Labels

**Date**: 2026-10-09 (config, smoke test, run, report)  **Config**: `configs/exp/012-synovitis-derived.yaml` (011 with `data.targets: derived-v0-synovitis`, no proxy)  **Commit**: `0d28e51` (queued at `e0e05c5`/`35c0dd3`; the run's `history.json` names its commit)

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

One segment per unit through the run queue on GPUs 1–3: 09:20–19:38 UTC on 2026-10-09 (10 h 18 min
from the start of fold 0, ~490 s per epoch in every fold; 011's folds 2–4 ran at ~364 s per epoch, so
012 was ~1 h 45 min slower). The report was read from the queue's console. CV is each unit's OOF
(the last epoch) on `derived-v0-synovitis`, over **12** Findings (Synovitis is no longer skipped). It
does not compare with 011's CV, which was over 11 Findings on `derived-v0`. The external check is the
mean of the five `best` models on the 58 held-out Labelled Studies, scored against the annotations, with no proxy.

| Fold | macro AUC (CV, 12) |
|---|---|
| 0 | 0.8518 |
| 1 | 0.8508 |
| 2 | 0.8395 |
| 3 | 0.8498 |
| 4 | 0.8551 |
| **CV mean** | **0.8494** |
| **External check, 5 units (12 / 11 without Synovitis)** | **0.877 / 0.889** (011: 0.885 with proxy / 0.896) |
| Public LB | not submitted |

Per Finding, CV (Derived Labels) and external check (58 annotated Studies), beside 011:

| Finding | CV | external | 011 external |
|---|---|---|---|
| ACL | 0.864 | 0.973 | 0.973 |
| MCL | 0.768 | 0.728 | 0.698 |
| Medial Meniscus | 0.907 | 0.910 | 0.929 |
| Lateral Meniscus | 0.821 | 0.801 | 0.825 |
| Medial OA | 0.881 | 0.981 | 0.981 |
| Lateral OA | 0.831 | 0.857 | 0.880 |
| PF OA | 0.828 | 0.826 | 0.824 |
| Effusion | 0.847 | 0.947 | 0.975 |
| **Synovitis** | **0.808** | **0.737 trained** | **0.761 proxy (Effusion)** |
| Baker's | 0.912 | 0.969 | 0.962 |
| Contusion | 0.840 | 0.907 | 0.904 |
| Fracture | 0.887 | 0.882 | 0.901 |
| **macro** | **0.849** (12) | **0.877** (12), 0.889 (11) | 0.885 (12, proxy), 0.896 (11) |

- **Trained Synovitis loses to the proxy**: 0.737 against 0.761 on the 58 Studies. The gap is well
  inside the noise of a one-Finding AUC on ~27 positives, but its direction is the one the rule reads.
  The head learns its Derived Labels (CV 0.808), and those labels miss about half the annotated
  positives (note 008), so what it learns ranks the annotations no better than Effusion does.
- **The other 11 Findings are no better**: 0.889 against 011's 0.896, a −0.007 change inside the ~0.027
  noise of a 5-unit external macro. Effusion drops the most (0.975 → 0.947), followed by Lateral OA,
  Lateral Meniscus, Medial Meniscus and Fracture (each about −0.02); MCL gains 0.030. Seed noise
  alone moves single Findings this much (note 010).
- Not re-reported with 012's own Effusion as the Synovitis proxy: with Effusion itself at 0.947
  against 011's 0.975, it would not beat 011 + proxy.

## Conclusion

**Discard.** Trained Synovitis (0.737) does not beat the Effusion proxy (0.761), and the external
macro over 12 (0.877) is below 011 + proxy (0.885). Per the rule fixed before the run, 012 is not
submitted. `derived-v0` (Synovitis weight 0) with the proxy stays, and 011 remains the leading
candidate (public LB 0.900). `derived-v0-synovitis` stays in `cache/targets/` as a record.

What this says about labels: for a Finding whose positives the Reports mostly leave unmentioned, a
better reading of the Report cannot add the missing positives, so a stronger LLM is unlikely to pay
for Synovitis (or PF OA, the same pattern). Next levers: the backbone A/B (ticket 07, 013/014 queued),
which targets MCL and Lateral Meniscus, then the final ensemble (ticket 08).
