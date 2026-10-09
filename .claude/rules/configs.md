---
paths:
  - "configs/**"
  - "scripts/train*"
  - "docs/experiments/**"
---

# Experiments and configs

- An experiment is `NNN-slug`; the same id names `configs/exp/NNN-slug.yaml`, `docs/experiments/NNN-slug.md` and `checkpoints/NNN-slug/`. `000` is the data audit. No external tracker.
- Every knob a run reads comes from its config: seed, fold, resolution, model, optimizer, epochs, paths profile. A run is reproducible from commit hash + config file; nothing is read from environment variables or hard-coded in the script. The one exception is runtime flags that change speed, never the result (`--gpus`, `--device`, `--workers`, `--max-micro-batch` of `scripts/train.py`, spec stories 43–46). They are passed on the command line and recorded in the run.
- Configs compose: `configs/exp/NNN-slug.yaml` sets only what differs from `configs/base.yaml`; the merged config is dumped next to the checkpoint.
- Required values without a default are `???` so a typo fails at load, not at epoch 3.
- Before a multi-hour run: smoke-test the same config with `--limit 8 --epochs 1`, checkpoint every epoch, and open the experiment note (from `TEMPLATE.md`) with config, commit and the question the run answers.
- A smoke test that must not write into `checkpoints/NNN-slug/` (the full run would refuse its `--limit`) runs a copy under a scratch id, `9NN-slug-smoke.yaml`, which has no note. A copy queued in `configs/queue/` is committed, and `tests/test_train_config.py` keeps it loading equal to `NNN-slug`.
- The experiment note records CV per fold, LB if submitted, and what changed versus the parent experiment, in that order.
