---
paths:
  - "src/rsna/models/**"
  - "src/rsna/train/**"
  - "src/rsna/infer/**"
  - "src/rsna/data/dataset.py"
---

# PyTorch code

- Seed once per run unit via `rsna.train.seeding.seed_everything(seed, deterministic)`: `torch`, `random`, `numpy`; every DataLoader's `worker_init_fn` calls `seed_worker` so numpy state is not duplicated across workers (training's also makes workers ignore SIGINT, so Ctrl-C reaches only the main process). Data draws never use that global state: the epoch order comes from (seed, epoch) and every draw for a Study from a generator seeded by (seed, epoch, Study) (`rsna.data.dataset`), so GPUs, micro-batch and workers never change what a Study looks like.
- Determinism is a config flag: `deterministic: true` sets `torch.use_deterministic_algorithms(True)`. Default off for speed, on when debugging a metric. `cudnn.benchmark` is always off: slower than the default even on the encoder's one fixed chunk shape (`docs/adr/0009`).
- A Study batch is Series uint8 `(B, N, K, H, W)` (N ≤ 8 Series padded to the batch's largest, K = 24 Slices) with a Series mask `(B, N)` (True = real) and Series Descriptor types `(B, N)`; the model returns logits `(B, 12)` in `FINDINGS` order (`docs/adr/0009`). State the layout of every tensor entering or leaving a public function. Changing it is an ADR.
- `Dataset.__getitem__` returns uint8 from the Cache; the uint8 -> float normalisation happens in exactly one named place, `rsna.train.inputs.to_model_input`, on the device.
- Augmentation parameters are drawn per Study in the Dataset (CPU, from the Study's generator) and applied on the device inside `to_model_input` by `rsna.train.augment`; its ranges come from the config's `augment` section. Evaluation and inference datasets get no `Augmentation` and draw nothing.
- A checkpoint is a dict: `epoch`, `step_in_epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `cfg`, `cv_auc`, `history`, written to a temporary name and renamed. `epoch` is the 0-based epoch it was written in and `step_in_epoch` the optimizer steps done in it: all of them at an epoch end, fewer after a clean stop (then `cv_auc` is NaN). `cv_auc` is the epoch's fold-validation macro AUC; `history` the unit's segments (`rsna.train.run`). Load with `map_location`; call `model.eval()` before any prediction.
- The model's own random draws (dropout, drop path) come from torch's global generator, reseeded before every optimizer step by `rsna.train.seeding.seed_step(seed, epoch, step, rank)`, so a unit resumed mid-epoch draws as an uninterrupted one; a checkpoint holds no generator state. These draws depend on the GPU count and micro-batch (one mask per forward pass), so 1-vs-N-GPU equality holds exactly only without stochastic layers.
- Device comes from the caller (`model.to(device)`); modules never call `.cuda()` on themselves.
- The Dataset memory-maps Cache arrays (`np.load(..., mmap_mode="r")`) from the in-RAM copy of the Cache (`docs/PLAN.md` milestone 4); it never loads the whole Cache into a process, so 4 ranks × N workers share one copy.
- Multi-GPU launches set `NCCL_CUMEM_ENABLE=0` in the launcher, never in the image: without it NCCL fails at init under WSL2 (note 001, `docs/environment.md`).
- Multi-GPU is one spawned rank per device (`rsna.train.run`), not the `DistributedDataParallel` wrapper: each rank's loss is normalised by the whole global batch's weight sum and the gradients are summed in one all-reduce before the step, so a rank with no Studies in a short last batch still takes part and N GPUs train as 1. Every collective (stop flag, gradients, validation gather) is called at the same point on every rank; only rank 0 writes files.
- DataLoader-using code is importable at top level and entry points sit under `if __name__ == "__main__":` (Windows uses spawn).
- The metric is macro AUC over the 12 Findings on out-of-fold predictions; log it per fold and averaged.
