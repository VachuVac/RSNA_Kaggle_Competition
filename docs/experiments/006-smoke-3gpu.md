# 006 — Smoke run on the real Cache, 3 GPUs

**Date**: 2026-10-05  **Config**: `configs/exp/006-smoke-3gpu.yaml` (base defaults, `targets: labelled-only`)  **Commit**: `7dab1c2`

Milestone 5 ticket 10 (spec stories 68, 83–84). The first full-length run on real data: 5 folds × seed 0, 3 GPUs (`--gpus 0,1,2`, the default), `torch.compile` on, the Cache read from RAM (`/ram-cache`). Its AUC means nothing (58 Labelled Studies, 11–12 per validation fold).

## Question

1. Do the loop, the multi-GPU path, compile and a real clean stop and resume work on the real machine?
2. What should the defaults be? Time per epoch, data-wait share, peak GPU memory per micro-batch, CPU cores, compile time. Is an epoch over ~15 min, which would bring mid-epoch checkpoints back?

## What had to change first

Each fix was found by this ticket's runs and committed before the 006 run.

- **No C++ compiler** (`0341c54`): the first compiled step failed in every rank with `InvalidCxxCompiler: No working C++ compiler found ... 'g++'`. Inductor runs a CPU ISA check that needs `g++`, and the base image has only `gcc`. `g++` is now in the Dockerfile, and the image was rebuilt.
- **cuDNN warm-up per encoder batch size** (`0341c54`, ADR-0009). The packed Series count changes every step, so the encoder's batch size did too. On an A5000 each new size cost ~24 s on its first call (forward + backward, bf16, ConvNeXt-T; 17 s of it in the encoder; the GRU is negligible) and 0.3–0.4 s afterwards. Without cuDNN there is no warm-up, but steady state is ~2× slower. The model now encodes the packed images in fixed chunks of `encoder_chunk: 96`, with the last chunk zero-padded, so there is one shape per process.

  | 3 GPUs, compile off, fold 0, labelled-only, 8 epochs | wall time | epochs |
  |---|---|---|
  | micro-batch 2, unchunked | 506 s | 210, 118, 61, 12, … s |
  | micro-batch 4, unchunked | 622 s | 123, 45, 109, 104, 36, 36, 60, 81 s |
  | micro-batch 4, chunks of 96 | **161 s** | 44 s, then 12–13 s |

  Epoch losses agree within 0.001 across the three runs (epoch 0: 0.6913 in all three). Encoder speed per image (forward + backward, gradient checkpointing, eager): chunk 24 3.84 ms, 48 2.50 ms, 96 2.33 ms, 192 2.28 ms. `cudnn.benchmark` on the fixed chunk took 56 s on its first call and 2.61 ms per image afterwards, so it stays off.
- **WSL2's pinned-memory limit under compile** (`7dab1c2`). With compile on, ranks 0 and 2 failed in the first backward pass with `CUDA error: out of memory`. The failure was inside inductor's autotuning (`copy_args_to_cpu_if_needed`), which saves the tensors a kernel overwrites to **pinned** host memory whenever they exceed the device's peak minus current allocation. A process here can pin only 1 GiB (measured: the fifth 256 MiB pinned block fails). Before every epoch's steps and every validation pass, `rsna.train.run` now allocates and frees 4 GiB on the GPU, which raises the peak so the copies stay on the GPU.

## Throughput (fold 0, 720 train Studies, one epoch)

Labelled-only epochs are only 4 steps long, so these runs used a scratch setup kept out of `cache/` and `configs/exp/`.
- **Training Targets**: `labelled-only`, with every Report-only Study given a weight of 1 on every Finding and random 0/1 values (`numpy.random.default_rng(0)`), written by `write_targets` as version `dummy-throughput` under a scratch Cache root. That root symlinks `tables/`, `series_headers.parquet` and the Cache v1 directory to `/workspace/cache`.
- **Paths**: a copy of `configs/paths.yaml` whose `container` profile points `cache`, `tables` and `checkpoints` at the scratch root, passed with `--paths`.
- **Config**: `folds: [0]`, `data.targets: dummy-throughput`, plus `model.compile: false` for the compile-off rows.
- **Run**: `python scripts/train.py --config <scratch>/9NN-throughput-….yaml --paths <scratch>/paths.yaml --epochs 1 --limit 720 [--max-micro-batch N] [--workers N]`, at commits `0341c54` (compile off) and `7dab1c2` (compile on). Values below are from the steady-state progress lines.

| compile | micro-batch × accumulation | workers / GPU | Studies/s | data wait | GPU peak (rank 0) | CPU cores |
|---|---|---|---|---|---|---|
| off | 2 × 2 | 4 | ~7.0 | 2 % | 7.3 GiB | 3.2 |
| off | 4 × 1 | 4 | ~7.5 | 2 % | 12.3 GiB | 3.2 |
| off | 4 × 1 | 2 | ~7.5 | 2 % | 12.3 GiB | 3.2 |
| **on** | 4 × 1 | 4 | **~10.4** | 3 % | 9.0 GiB | 3.3–3.6 |

Ticket 07's demo, before these changes (compile off, unchunked, micro-batch 2, from `D:`), ran at ~3 Studies/s with 19–26 % data wait. Validation runs at ~26 Studies/s. Encoder alone on one GPU, chunk 96: eager 2.50 ms per image, compiled 1.71 ms per image (−32 %).

**Compile and warm-up per process**: about 70 s from the launch to the first step. That is ~20 s to load the tables, Cache index and Training Targets, then ~45 s for the first compiled step (fold 0: 46 s; after the resume: 43 s). The first validation compiles the evaluation graph, which adds ~15–20 s. Later units in the same process do not compile again (fold 1's epoch 0 took 15 s).

**A Derived-Label fold** (~3 526 train and ~881 validation Studies) is an extrapolation from these rates, not a measured epoch: at 10.4 Studies/s, ~5.7 min of training and ~0.6 min of validation, so **~6.3 min per epoch**. That is ~65 min per 10-epoch unit, ~5.5 h for 5 folds and ~2.2 h for the two extra noise-floor seeds. Ticket 07's estimate was 19 min per epoch and ~16 h for 5 folds.

## The 006 run

```
python scripts/train.py --config configs/exp/006-smoke-3gpu.yaml      # segment 1
touch checkpoints/006-smoke-3gpu/STOP                                 # after fold 1 epoch 3
python scripts/train.py --config configs/exp/006-smoke-3gpu.yaml      # segment 2, same command
```

- Segment 1 (256 s): fold 0 finished; fold 1 logged `stopped (STOP) at epoch 4 step 1, saved` and the script exited 0.
- Segment 2 (511 s): `fold 0 seed 0: finished, skipped`, then `fold 1 seed 0: resuming at epoch 4 step 1/4`, and folds 1–4 finished. No traceback in either segment.
- Labelled-only epochs (46–47 train Studies, 4 steps) took 10–16 s each after a process's first epoch, which took 61–66 s. Data wait is 15 % in these short epochs and 34–36 % in the first step of a unit, because workers restart every epoch. Long epochs show 2–3 %. Peak GPU memory (rank 0, per progress line) was 6.6–10.7 GiB. CPU: 3 cores in steady state, 4–5 while workers start.
- Train loss fell from 0.693 to ~0.60–0.61 within 3 epochs in folds 0, 2, 3 and 4, like the compile-off runs; fold 1 settled at ~0.62. The scalar (RGB-averaged) input normalisation from ticket 05 shows no visible harm in the first epochs, although 46 Studies cannot show a small effect.

| Fold | macro AUC (final epoch) | per-Finding notes |
|---|---|---|
| 0 | 0.519 | |
| 1 | 0.548 | Lateral OA skipped (one class in the fold) |
| 2 | 0.464 | |
| 3 | 0.517 | Baker's skipped |
| 4 | 0.581 | |
| CV mean | 0.526 | meaningless at 58 Studies |
| Public LB | — | not submitted |

## Defaults chosen

- `--max-micro-batch` **4** (was 2). It is ~7 % faster than 2 and peaks at 9.0 GiB with compile (12.3 GiB without) of the A5000's 24 GiB. On 3 GPUs this means micro-batch 4 × accumulation 1.
- `--workers` stays **4** per GPU. 2 performed the same from RAM; 4 leaves margin for a larger Cache (384²) or heavier sampling. CPU use stays at ~3 cores, far under the 16-core budget.
- `model.compile: true` stays, with `encoder_chunk: 96` (static shapes). The autotune headroom needs 4 GiB of free GPU memory for a moment at each epoch's start and each validation pass.
- **No mid-epoch periodic checkpoints**: a real epoch is ~6.3 min, well under ~15 min. A clean stop already saves mid-epoch, and a crash loses at most one epoch.

## Conclusion

Keep. The loop, 3-GPU training, compile, the RAM Cache, a clean stop and a resume all work on the real machine. Throughput is ~3.5× ticket 07's, so a 5-fold Derived-Label baseline fits in about 5.5 h. For ticket 14 (inference, one Study at a time), the fixed chunk costs more: ~130 images pad to 192, ~48 % extra encoder work, so inference may want a smaller chunk or several Studies per call. Next: ticket 14 (model in the Submission notebook) and ticket 15 (baseline and noise floor) once Derived Labels v0 exist. The Cache-in-RAM decision is ADR-0010.
