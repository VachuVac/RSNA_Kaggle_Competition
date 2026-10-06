# 008 — Derived Labels v0

**Date**: 2026-10-06  **Config**: `configs/labels/derived-v0.yaml` (labeller config, not a training run)  **Commit**: pass `917354c`, Training Targets and locked score `6f379c3`

Not a training experiment: milestone 6 ticket 06 (spec stories 21, 23, 24). The local LLM read every one of
the 4 407 train Reports against Finding definitions v2. Its Report Statuses were mapped to the
Training Target version `derived-v0` (`cache/targets/derived-v0.parquet`), and the locked split was
scored once. Only the local model read the Reports. No Report text or evidence phrase appears here,
and disagreements are described by category only. The model choice and the definitions iterations
are in milestone 6 ticket 05's comments, and the PLAN summarises them.

## Setup

- **Model**: `openai/gpt-oss-20b` at revision `6cee5e81ee83917806bbde320786a8fb61efebee`, weights
  record hash `4fa4917e76b558f5847c7ae9f69dcbedcec7d7d241390a4ac2590b053ae7e696` (matched by
  `scripts/derive_labels.py` before loading). Reasoning effort low.
- **Definitions** v2 (`configs/labels/definitions/v2.yaml`), prompt hash `6b386ff3…755b58`.
- **Decoding**: greedy, `max_tokens` 4096, up to 3 attempts (a repair turn after a malformed answer).
- **Engine**: vLLM 0.11.0, the `label` image's version, from a scratch venv on GPU 3, because
  Docker is not reachable from inside the Training Container. `--max-model-len 6144`,
  `--gpu-memory-utilization 0.92`, `--batch 128`.
- **Mapping**: `present` → 1, `absent` / `not mentioned` → 0, each with weight 1; `uncertain` →
  weight 0. **Synovitis has weight 0** on every Report-only Study. Labelled Studies keep their
  annotation (source `annotation`).
- **Bar**: locked macro κ ≥ 0.6. It is read over the 11 Findings with weight 1, because Synovitis
  carries no Derived Label in this version. This was recorded in the config before the locked split
  was scored. The ledger keeps κ for all 12.

Commands, in order:

```
scripts/derive_labels.py --config configs/labels/derived-v0.yaml --studies all   # GPU 3
scripts/label_agreement.py --config configs/labels/derived-v0.yaml                 # dev
scripts/write_derived_targets.py --config configs/labels/derived-v0.yaml --score-locked
```

## Results

### The pass

| | |
|---|---|
| Reports | 4 407 (every train Study) |
| Wall time | 9 679 s (2 h 41 min) |
| Throughput | 0.46 Reports/s; ~1 400 prompt tok/s, ~270 output tok/s |
| Tokens | 13.69 M prompt (~3.1 k per Report, ~2.4 k of it instructions and examples), 2.62 M output |
| Attempts | 4 197 Studies in 1, 68 in 2, 142 in 3 (4 759 in total) |
| **Failures** | **32 (0.73 %)**: 24 answers missing a Finding, 8 with no JSON object after 3 attempts. These Studies are `uncertain` on every Finding (weight 0). None is a Labelled Study. |

Throughput is below ticket 05's 0.63 Reports/s (measured on 256 Studies). Each batch of 128 waits
for its slowest answers and repair turns, and GPU utilisation drops at batch tails. The spec's
"under an hour" is missed by a factor of ~2.7. That does not matter for v0, but a v1 rerun costs
the same.

### Status counts per Report language

Summed over the 12 Findings (cells = Studies × 12).

| language | Studies | present | absent | uncertain | not mentioned | failures |
|---|---|---|---|---|---|---|
| en | 1 736 | 4 672 | 10 648 | 541 | 4 971 | 18 |
| es | 683 | 1 599 | 2 594 | 76 | 3 927 | 1 |
| tr | 546 | 1 531 | 2 562 | 165 | 2 294 | 3 |
| hr | 404 | 1 672 | 1 903 | 178 | 1 095 | 2 |
| el | 321 | 1 015 | 725 | 115 | 1 997 | 7 |
| de | 262 | 758 | 1 672 | 68 | 646 | 1 |
| bg | 220 | 628 | 1 001 | 6 | 1 005 | 0 |
| nl | 153 | 465 | 701 | 18 | 652 | 0 |
| fr | 81 | 268 | 550 | 13 | 141 | 0 |
| other | 1 | 4 | 5 | 0 | 3 | 0 |

Greek has the highest failure rate (7 of 321, 2.2 %) and the highest share of `uncertain` and
`not mentioned`. French has no Labelled Study, so its agreement is unmeasured.

### Status counts per Finding

| Finding | present | absent | uncertain | not mentioned |
|---|---|---|---|---|
| ACL | 834 | 2 728 | 268 | 577 |
| MCL | 578 | 3 002 | 197 | 630 |
| Medial Meniscus | 1 874 | 2 135 | 141 | 257 |
| Lateral Meniscus | 746 | 3 130 | 105 | 426 |
| Medial OA | 1 499 | 1 089 | 33 | 1 786 |
| Lateral OA | 866 | 1 173 | 33 | 2 335 |
| PF OA | 1 555 | 1 369 | 34 | 1 449 |
| Effusion | 1 627 | 2 432 | 33 | 315 |
| Synovitis | 791 | 251 | 93 | 3 272 |
| Baker's | 1 042 | 1 481 | 33 | 1 851 |
| Contusion | 1 009 | 1 149 | 97 | 2 152 |
| Fracture | 191 | 2 422 | 113 | 1 681 |

The 33–34 `uncertain` of the OA, Effusion and Baker's rows are the 32 failed Studies plus one or two. ACL, MCL and
Fracture are the Findings the model hedges on most.

### Derived Label prevalence: Report-only vs Labelled

`report-only` is the mean Derived Label over Report-only Studies with weight 1. `weighted` is the
share of Report-only Studies with weight 1. `labelled` is the annotated prevalence over all 58
Labelled Studies.

| Finding | labelled | report-only | weighted |
|---|---|---|---|
| ACL | 0.414 | 0.197 | 0.939 |
| MCL | 0.155 | 0.135 | 0.955 |
| Medial Meniscus | 0.448 | 0.438 | 0.968 |
| Lateral Meniscus | 0.397 | 0.170 | 0.977 |
| Medial OA | 0.259 | 0.343 | 0.992 |
| Lateral OA | 0.190 | 0.197 | 0.992 |
| PF OA | 0.362 | 0.357 | 0.992 |
| Effusion | 0.603 | 0.369 | 0.992 |
| Synovitis | 0.466 | — (weight 0) | 0.000 |
| Baker's | 0.207 | 0.238 | 0.992 |
| Contusion | 0.328 | 0.230 | 0.978 |
| Fracture | 0.310 | 0.041 | 0.974 |

The 58 are known to be positive-rich, so lower Report-only prevalence is expected (spec, Further
Notes). Medial OA and Baker's come out higher on Report-only Studies, which fits the over-positive
OA labels seen on the dev split. **Fracture at 4 %** against 31 % stands out. Together with its low
locked sensitivity (2 of 6), it suggests the annotators counted lesions as fractures that
definitions v2 does not, for example osteochondral defects or subchondral insufficiency. This is a
v1 question.

### Agreement

κ per Finding. Dev is this pass's statuses on the 29 dev Studies; it is a third greedy run of v2, after
ticket 05's two runs (0.584, 0.589). Locked is the one score in
`cache/derived-labels/locked-ledger.jsonl` (seed 0, commit `6f379c3`).

| Finding | dev κ | dev sens / spec | locked κ | locked sens / spec | locked tp / fp / fn / tn |
|---|---|---|---|---|---|
| ACL | 0.64 | 1.00 / 0.71 | **1.00** | 1.00 / 1.00 | 14 / 0 / 0 / 13 |
| MCL | 0.59 | 1.00 / 0.84 | 0.50 | 1.00 / 0.74 | 5 / 6 / 0 / 17 |
| Medial Meniscus | 0.85 | 1.00 / 0.83 | 0.72 | 0.91 / 0.83 | 10 / 3 / 1 / 15 |
| Lateral Meniscus | 0.54 | 0.73 / 0.81 | 0.77 | 0.90 / 0.88 | 9 / 2 / 1 / 15 |
| Medial OA | 0.71 | 0.82 / 0.89 | 0.59 | 1.00 / 0.84 | 4 / 4 / 0 / 21 |
| Lateral OA | 0.29 | 0.75 / 0.72 | 0.81 | 0.86 / 0.95 | 6 / 1 / 1 / 21 |
| PF OA | 0.39 | 0.55 / 0.83 | 0.49 | 0.50 / 0.95 | 5 / 1 / 5 / 18 |
| Effusion | 0.56 | 0.79 / 0.80 | **0.29** | 0.75 / 0.54 | 12 / 6 / 4 / 7 |
| Synovitis (weight 0) | 0.31 | 0.57 / 0.73 | 0.64 | 0.69 / 0.93 | 9 / 1 / 4 / 14 |
| Baker's | 0.83 | 1.00 / 0.91 | 0.58 | 0.80 / 0.88 | 4 / 3 / 1 / 21 |
| Contusion | 0.40 | 0.89 / 0.60 | 0.36 | 0.70 / 0.68 | 7 / 6 / 3 / 13 |
| Fracture | 0.85 | 1.00 / 0.89 | **0.28** | 0.33 / 0.91 | 2 / 2 / 4 / 20 |
| **macro κ, 12 Findings** | 0.580 | | 0.586 | | |
| **macro κ, 11 with weight 1 (the bar)** | 0.605 | | **0.581** | | |

**v0 misses the bar: locked macro κ 0.581 < 0.6.** Per the spec, v0 still ships for the baseline.
Its weight-0 Findings are those that failed on the dev split, which is Synovitis alone. They are not
revised from the locked score, because that would tune on the locked split. A v1 continues alongside
training (milestone 6 ticket 07).

Reading the two splits together (29 Studies each, ~4–16 positives per Finding):

- **Per-Finding κ swings by up to ±0.5 between splits** (Fracture 0.85 → 0.28, Lateral OA 0.29 →
  0.81, ACL 0.64 → 1.00). The macro κ is stable (0.605 vs 0.581); per-Finding κ is not, as the
  spec warned. Only Findings weak on both splits are clearly weak: **PF OA** (0.39 / 0.49:
  `not mentioned` → 0 misses about half the positives on both splits), **Contusion** (0.40 / 0.36:
  over-positive, specificity 0.60 / 0.68) and **Effusion** (0.56 / 0.29: specificity 0.54 on the
  locked split, which has 13 annotated negatives).
- **Fracture** locked is under-positive (4 false negatives of 6). On the dev split it was nearly
  perfect. Together with the 4 % Report-only prevalence, it is the first Finding to look at in v1.
- **Synovitis** reaches 0.64 on the locked split. The weight-0 decision came from the dev split
  (0.14–0.31 over five runs, with about half its positives unmentioned) and stands for v0. Whether
  Synovitis can have weight 1 is a v1 question, to be decided on the dev split again.
- **MCL** is over-positive on the locked split (6 false positives, sensitivity 1.00). Ticket 05's v1
  rule (MPFL is not the MCL) did not remove all of them. Grade I sprains may be the remaining
  category.

### Rerun determinism

This pass relabelled the dev Studies in different batches from ticket 05's runs, so it is one more
determinism sample. Dev macro κ went 0.584 → 0.589 → 0.580 over three v2 runs. Ticket 05 measured
2.9 % changed status cells between two runs.

## External check (milestone 5 ticket 15)

Milestone 5's external check scores the image model on all 58 Labelled Studies. The dev split tuned
the labels, not the image model, so that check stays valid. It is not independent of the label
choices, though: definitions v1/v2 encode thresholds read off the dev split's annotations.

## Conclusion

Ship `derived-v0` as the Training Target version for milestone 5 ticket 15 (4 407 rows: 58
`annotation`, 4 349 `derived:derived-v0`). Hold the Labelled Studies out of training. After this note, the 0.6 κ bar was dropped as a
gate (developer, 2026-10-06), since the competition scores AUC and never sees κ. Milestone 6
ticket 07 (v1) waits for the baseline. It changes only the Findings whose external-check AUC and
v0 labels are both weak, works on the dev split only, and is done when a training run on v1 beats
v0. Candidates from this note:

1. a Fracture definition that covers the borderline lesions;
2. per-Finding `not mentioned` → weight 0 for PF OA (needs a config schema change);
3. Synovitis back at weight 1 if its dev κ holds;
4. the Effusion and Contusion specificity;
5. throughput (`--max-model-len` or a second GPU), so a v1 pass costs less than 2 h 41 min.
