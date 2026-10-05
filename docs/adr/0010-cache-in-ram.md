# Cache in RAM, `D:` as the master copy

Training reads the Cache (ADR-0008) at random: every step memory-maps a few Series per Study and reads only the K = 24 resampled Slices of each, from 24 386 per-Series files (53.8 GB for Cache v1). The master copy lives on the `D:` bind mount. From inside the container, `D:` reads at ~135–155 MB/s whether or not the file was read before (note 001), and opening small files costs ~260 files/s. The machine is a shared server: other people use the GPUs, the WSL VM has ~283 GB of RAM and no swap, and nothing may be copied to `C:` or `F:`.

- **Copy once per container start into a size-capped `tmpfs`**: a 70 GB `tmpfs` at `/ram-cache` in the compose `train` service (mode 1777, so the non-root user can write it), and `ram_cache` in the `container` profile of `configs/paths.yaml`. `scripts/copy_cache_to_ram.py` copies the Cache version in use from `/workspace/cache`. The copy is idempotent: only missing or size-mismatched files are copied, everything is checked against the Cache index and `params.json`, and a completion marker is written last (`rsna.data.cache.copy_to_ram`).
- **Resolver with fallback**: `rsna.data.cache.resolve_version` returns the RAM copy only when its marker matches the version on `D:` and every copied file is present at its size. Otherwise it returns the `D:` copy and logs a warning, so a missing copy slows a run but never stops or corrupts it.
- **One copy for every process**: all ranks and DataLoader workers memory-map the same files, so the page cache holds one copy, not one per process.
- **`D:` stays the master**: the Preprocessing Pass writes there, and the `tmpfs` empties on every container stop, so the copy is rebuilt after each start (~6 min).

**Measured**:
- First copy (ticket 09, 2026-10-02): 24 389 files, 53.75 GB in 371 s (145 MB/s). Second measurement after a rebuild (ticket 10, 2026-10-05): 345 s (156 MB/s). A rerun on a complete copy takes 63 s, all of it the size check against `D:`.
- Read back from RAM: 53.72 GB in 18.4 s (2.9 GB/s), ~50× the `D:` rate.
- Footprint: 51 GB of the 70 GB `tmpfs`, beside the 64 GB `shm_size`; 134 GB of the VM's ~283 GB if both fill to their caps. The 19 GB left fits a second, smaller Cache version only. A 384² Cache (~118 GB) fits the VM but needs a bigger cap (and probably a smaller `shm`); a 512² one (~210 GB) does not fit.
- In training (note 006): data wait is 2–3 % of step time at 7.5–10.4 Studies/s on 3 GPUs, with 4 workers per GPU (2 do as well) and ~3 CPU cores in total. Reading from `D:`, the ticket 07 demo waited 19–26 % of step time at ~3 Studies/s. A Derived-Label epoch reads ~30 GB (5.4 Series × 24 Slices × 64 KB ≈ 8.5 MB per Study), which at `D:`'s ~150 MB/s is ~3.3 min of the ~6.3 min epoch, before any per-file latency.

**Considered options**:
- *Read from `D:` directly*: 19–26 % data wait already at a third of today's throughput, and bandwidth alone would take about half of each epoch's time.
- *A Docker named volume on the VHDX* (note 001's first idea): faster than the bind mount but still disk, and a second full copy to keep in sync.
- *Load the whole Cache into each process*: one copy per rank and per worker, which does not fit.
- *Sharded files* (fewer, bigger files): they address `D:`'s per-file cost, which RAM removes anyway; at most ~1.5 min per full epoch to gain (PLAN, milestone 4).

**Consequences**:
- Run `python scripts/copy_cache_to_ram.py` after every container start (`env/docker/README.md`), and keep one long-lived container per training session.
- The 70 GB cap is an `env/docker/compose.yaml` setting. Raising it, or using a second Cache version, means checking that the `tmpfs` plus `shm` still leaves the run room in the VM (`tests/test_container_definition.py` checks the sum).
- A recreated container starts with an empty `tmpfs`; until the copy completes, a run reads from `D:` with a warning in its log.
