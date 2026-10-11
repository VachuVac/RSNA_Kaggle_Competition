# 015 — Final ensemble: 011's recipe with the Labelled Studies in training

**Date**: 2026-10-11 (config, smoke test, queued)  **Config**: `configs/exp/015-final-ensemble.yaml` (011 with `hold_out_labelled: false`, `seeds: [0, 1]`)  **Commit**: pending (the run's `history.json`)

Milestone 7 ticket 08, final pick 1. The parent is `011-longer-training` (note 011: CV 0.849,
external check 0.885 with the Synovitis proxy, public LB 0.900), the recipe frozen on 2026-10-11:
05 (note 012), 07 (notes 013, 014) lost and 06 is shelved. Decisions from the ticket 08 grilling on
2026-10-11, checked in `docs/research/final-ensemble-recommendations.md`.

## Question

Does 011's recipe, trained with the 58 Labelled Studies in and averaged over 2 seeds, beat 011 on
the public LB? And how large is the seed spread of 011's recipe (never measured; note 010's ~0.015
comes from the 10-epoch recipe with fold 3's stall)?

## Setup

What differs from 011, nothing else:

| | 011-longer-training | 015 |
|---|---|---|
| `data.hold_out_labelled` | true | **false** (the Labelled Studies are trained on, and validated in their fold) |
| `seeds` | [0] | **[0, 1]** (10 units) |

Same Training Target version (`derived-v0`, Synovitis weight 0 on Report-only Studies, so Synovitis
learns only from the ~46 Labelled Studies in each unit's training folds), same Synovitis proxy
(`{Synovitis: Effusion}`). With the hold-out off, the report's external check scores the mean of the
units' out-of-fold predictions on the 58 Labelled Studies against the annotations: each Labelled
Study is predicted by the models that did not train on it, but those models trained on the other
Labelled Studies, so it is a weaker check than 011's hold-out.

Run through the queue on GPUs 1–3 (`configs/queue/main.yaml`; the stopped 014 job is removed so it is
not resumed). Expected 17–21 h (011: 8 h 33 min for 5 units; 013's units took ~2 h 17 min).

Smoke test (2026-10-11, inside the container, queue idle): the same config under a scratch id with
`--limit 8 --epochs 1 --gpus 1,2,3`: 10 units (5 folds × seeds 0 and 1), exit 0; no Labelled Study in
the 8-Study sample, so the report's external check is empty there.

Decisions fixed before the run:

- **Synovitis**: ship the proxy, unless re-reporting 015 without `predict.proxies` (no training) shows
  the trained head ahead of the proxy by ≥ ~0.05 on the 58 out-of-fold Studies (~27 positives, so
  smaller gaps are noise).
- **Third seed**: only if the hidden-test scoring time of 011's submission (Kaggle Submissions page)
  scaled from 5 to 15 units stays within ~5 h.
- **Submit** 015 through ticket 02 as final pick 1 once bundled and validated; pick 2 is the best
  held-out candidate by public LB (today 011, 0.900). The developer selects both on Kaggle.

## Results

Pending.

## Conclusion

Pending.
