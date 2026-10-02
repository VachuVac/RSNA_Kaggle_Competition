# 002 — Preprocessing Pass

**Date**: 2026-10-01  **Config**: transform defaults (`s256-mmpad-p005-995`, ADR-0008)  **Commit**: `b6f6229` (recorded in the Cache's `params.json`)

Not an experiment: the record of building Cache v1 from the Raw Data on `Z:`. The runbook was
committed before the run; the Pilot and Outcome sections come from the console output the
developer ran it with.

## Runbook (the developer or the Host Agent, Windows PowerShell, Prep Env)

**No commit from anyone (Container Agent, Host Agent, developer) between the first pilot run and
the verifier.** A Cache version records the commit that built it and refuses to continue under
another (`rsna.data.cache.write_params`), so a commit mid-run breaks the next pilot run and any
resume. The checkout on `D:` is the one the Training Container sees, so there is nothing to pull.

### 0. Prepare

```powershell
cd D:\Vachuskuv_pruser\RSNA
conda activate D:\Vachuskuv_pruser\envs\rsna-prep    # refrozen 2026-10-01, ticket 07
git log --oneline -1                                  # note the commit; it must stay HEAD until step 5
Get-PSDrive D | Select-Object Used, Free              # need ~60 GB free for the Cache
```

### 1. Pilot: choose `--workers` and `--threads` (~10–20 min, ~10 GB into a throwaway root)

Nine runs of 200 Series each. `--limit` takes the next Series not yet in the pilot Cache, so every
run reads files no earlier run read and the Windows file cache cannot inflate MB/s. 200 Series is
~4–5 GB, enough to amortise starting the worker processes.

```powershell
foreach ($w in 8, 16, 32) { foreach ($t in 1, 4, 8) {
    Write-Host "=== workers $w threads $t ==="
    python scripts\preprocess.py --limit 200 --workers $w --threads $t `
        --cache-root D:\Vachuskuv_pruser\RSNA\cache\pilot --log-file logs\pilot.log
    if ($LASTEXITCODE -ne 0) { Write-Host "exit $LASTEXITCODE, stopping"; break }
} }
```

Paste back:

```powershell
Select-String -Path logs\pilot.log -Pattern "workers x|200/200"
```

On a non-zero exit, paste the console output and the last 40 lines of `logs\pilot.log` instead.

### 2. Delete the pilot Cache

```powershell
Remove-Item -Recurse -Force D:\Vachuskuv_pruser\RSNA\cache\pilot
```

### 3. Full run (1.5–4 h; bandwidth floor ~1.5 h at 104 MB/s)

With the setting chosen in the Pilot section (`W` and `T`):

```powershell
python scripts\preprocess.py --workers W --threads T
```

Writes `cache\s256-mmpad-p005-995\` and appends progress every 30 s to `logs\preprocess.log`
(Series/s, Slices/s, MB/s, ETA). Watch it from a second window:

```powershell
Get-Content logs\preprocess.log -Tail 3 -Wait
```

If it is interrupted (share drop, session logoff), run the same command again from the same
commit: finished Series are skipped. Exit 1 means more than 1 % of Series failed; no tables are
written and the log has the errors. Paste the console output and the log tail.

### 4. Verify

```powershell
python scripts\preprocess.py --verify
echo $LASTEXITCODE
```

Must exit 0. Paste the whole report and the last lines of the full run's console output (the
`wrote ...` line and the status counts).

### 5. Push

Only after step 4 passed and the Container Agent has written the Outcome section:
`git push` from Windows.

## Pilot

2026-10-01 10:00–10:15, commit `b6f6229`, 200 new Series per run (1 800 in total, all `ok`, 0
failed), final line of each run in `logs/pilot.log`. The clock starts after the ~29 s of loading
the manifest and planning tasks, so MB/s is reading and transforming only.

| workers | threads | Series/s | Slices/s | MB/s |
|---|---|---|---|---|
| 8 | 1 | 2.41 | 82.2 | 54.7 |
| 8 | 4 | 3.72 | 129.2 | 79.9 |
| 8 | 8 | 3.32 | 112.8 | 91.1 |
| 16 | 1 | 3.12 | 99.8 | 65.5 |
| 16 | 4 | 2.80 | 122.4 | 88.8 |
| 16 | 8 | 3.50 | 112.8 | 93.2 |
| 32 | 1 | 3.01 | 100.1 | 68.5 |
| 32 | 4 | 3.05 | 105.8 | 86.8 |
| 32 | 8 | 3.53 | 123.6 | 86.4 |

Threads per worker matter more than workers: one thread stays at 55–69 MB/s at any worker count
(each worker waits on one SMB read at a time); eight threads reach 86–93 MB/s at every worker
count, near `Z:`'s 104 MB/s sequential read, and 32 workers are no faster than 8. Series/s and
Slices/s vary with Series size; MB/s is the comparable figure. Runs last ~1 min on different
Series, so differences of a few MB/s are noise.

Chosen: **8 workers × 8 threads**, the smallest setting within ~5 % of the best (16 × 8, 93.2 MB/s).
Expected full run: 569 GB at ~90 MB/s ≈ 1 h 45 min.

Noticed: a run whose last progress tick falls at the end logs its final line twice (16 × 1,
32 × 1); cosmetic.

## Outcome

Full run 2026-10-01 10:23–12:04 in the Prep Env, `--workers 8 --threads 8`, commit `b6f6229`,
log `logs/preprocess.log`; verifier run straight after.

| | |
|---|---|
| Wall time | 6 055 s (1 h 41 min) of processing + ~30 s loading the manifest and planning |
| Throughput | 94.1 MB/s, 4.03 Series/s, 135.4 Slices/s; flat from the first 10 min to the end |
| Series | 24 386 processed = the Series table (24 371 train + 15 test placeholder); 0 missing, 0 extra |
| Status | `ok` 24 386; `empty` 0, `constant` 0, `failed` 0 |
| Slices | 819 633 kept of 819 635 in the manifest |
| Exclusions | `decode_error` 2; no `off_plane`, no `duplicate_position` |
| Order keys | `position` 24 386 (no fallback to `InstanceNumber` or SOP) |
| Odd geometry among kept Slices | none: no other shape, none without position, orientation or spacing |
| Arrays vs index | 0 `ok` Series without an array, 0 shape or dtype mismatches |
| Cache size | 53.8 GB on `D:` (`cache/s256-mmpad-p005-995/`) |
| Verifier | verdict OK, exit 0 |

The two `decode_error` Slices both hold exactly half the pixel bytes their header declares:

- `train_series/…34685905030370793639196564723935583035/…39396636671446532796538574315802928348/…41947538458330624797291612781685746320.dcm`: 409 600 of 819 200 bytes.
- `train_series/…37833587429731221455928642963031995680/…31160785238781353848727311763596115703/…66460523372602171398246641420761543626.dcm`: 173 056 of 346 112 bytes.

Cause (ticket 12, header inspection with `scripts/inspect_slices.py` on `Z:`, 2026-10-02): both
are **8-bit pixel data under a 16-bit header**, one byte per pixel, not truncation. The files are
complete: the PixelData element's own length field is the half length and the bytes present
match it, and file size minus pixel bytes is the same as on the sibling Slice of the same Series
(1 452 B and 1 504 B). The bytes hold exactly Rows × Columns values; read as uint8 at
(Rows, Columns) they form a smooth image (row-to-row correlation 0.988 and 0.985, max 211 and
181). Read as 16-bit they cannot be the declared data: values reach 54 227 and 44 976 against
`BitsStored` 12 (ceiling 4 095), and the high bytes reach 211 and 175 where the siblings' stay at
2 and 1. Headers otherwise match the siblings (Siemens Skyra syngo MR E11; Siemens Healthineers
MAGNETOM Lumina syngo MR XA60). Their Series kept every other Slice. Recommendation (the
developer decides): keep both excluded in Cache v1 (2 of 819 635 Slices); the transform already
skips such a Slice in the hidden test set without losing its Series, and decoding it as 8-bit
would put it on an intensity scale its Series does not share. Details and the costed alternative in ticket 12.

The odd cases the design guards against (off-plane Slices, duplicate positions, shape mismatches,
missing geometry tags) did not occur once in the 24 386 Series; the guards stay, since the hidden
test set is not this download.

Spot-check on the real Cache (`notebooks/spot-check-cache.ipynb`, run headless 2026-10-02 by the
developer, images reviewed by the Container Agent): 20 random Series per plane (Sagittal 9 871,
Coronal 8 613, Axial 5 902 Series in the Cache) and one full stack per plane.

- **Orientation**: consistent within each plane: Sagittal and Coronal upright, Axial with the
  patella at the top. No mirrored or rotated Series seen.
- **Slice order**: the three full stacks run smoothly from one side of the knee to the other (no
  jumps or reversals).
- **Padding**: only at the edges; anatomy never cut.
- **Intensity**: fluid bright without flat saturation on fat-suppressed Series; non-fat-suppressed
  Series not washed out. `p_low` is 0 in nearly every Series (background air exceeds 0.5 % of the
  voxels), so the upper percentile does the scaling.
- **Worth knowing for milestone 5**: the long 3D Axial Series (S = 160–176) have a wide,
  non-square field of view, so after the millimetre-preserving pad the knee spans only ~80 px of
  the 256 tile. That is the transform working as designed (ADR-0008), but those Series carry
  much less detail; a fixed-millimetre crop at training time (possible from the recorded
  geometry) would recover it.
- Order is by position along the Slice normal in patient coordinates, so in anatomical terms a
  Sagittal stack runs medial→lateral in one knee and lateral→medial in the other. Not a defect;
  the model must not assume a direction (flip augmentation along S, or laterality as an input).

## Conclusion

Cache v1 `s256-mmpad-p005-995` is complete and verified: every Series of both splits, ordered by
position, 53.8 GB, built in 1 h 41 min at ~90 % of `Z:`'s sequential read speed. It is the input
for milestone 5. Threads per worker were the lever, not processes. A rerun at another resolution
would cost the same ~1 h 45 min.
