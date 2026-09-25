---
paths:
  - "src/rsna/models/**"
  - "src/rsna/train/**"
  - "src/rsna/infer/**"
  - "src/rsna/data/dataset.py"
---

# PyTorch code

- Seed once at run start via `rsna.train.seed_everything(cfg.seed)`: `torch`, `random`, `numpy`, and a `torch.Generator` for DataLoader shuffling; every DataLoader gets `worker_init_fn=seed_worker` so numpy state is not duplicated across workers.
- Determinism is a config flag: `deterministic: true` sets `torch.use_deterministic_algorithms(True)` and `cudnn.benchmark = False`. Default off for speed, on when debugging a metric.
- Default tensor layout for a Study batch is `(B, S, H, W)` with S = Slices; state the layout of every tensor entering or leaving a public function. Changing the default is an ADR.
- `Dataset.__getitem__` returns uint8 from the Cache; the uint8 -> float normalisation happens in exactly one named place.
- A checkpoint is a dict: `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `cfg`, `cv_auc`. Load with `map_location`; call `model.eval()` before any prediction.
- Device comes from the caller (`model.to(device)`); modules never call `.cuda()` on themselves.
- The Dataset memory-maps Cache arrays (`np.load(..., mmap_mode="r")`) from the in-RAM copy of the Cache (`docs/PLAN.md` milestone 4); it never loads the whole Cache into a process, so 4 ranks × N workers share one copy.
- Multi-GPU launches set `NCCL_CUMEM_ENABLE=0` in the launcher, never in the image: without it NCCL fails at init under WSL2 (note 001, `docs/environment.md`).
- DataLoader-using code is importable at top level and entry points sit under `if __name__ == "__main__":` (Windows uses spawn).
- The metric is macro AUC over the 12 Findings on out-of-fold predictions; log it per fold and averaged.
