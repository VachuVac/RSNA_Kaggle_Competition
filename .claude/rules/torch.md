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
- DataLoader-using code is importable at top level and entry points sit under `if __name__ == "__main__":` (Windows uses spawn).
- The metric is macro AUC over the 12 Findings on out-of-fold predictions; log it per fold and averaged.
