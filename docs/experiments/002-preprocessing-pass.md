# 002 — Preprocessing Pass

**Date**: 2026-10-01 →  **Config**: transform defaults (`s256-mmpad-p005-995`, ADR-0008)  **Commit**: the commit that adds this runbook (recorded in the Cache's `params.json`)

Not an experiment: the record of building Cache v1 from the Raw Data on `Z:`. Draft: the runbook
is filled in before the run; the Pilot and Outcome sections are filled in from what the Host
Agent pastes back.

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

| workers | threads | Series/s | Slices/s | MB/s |
|---|---|---|---|---|
| | | | | |

Chosen: — (smallest setting within ~5 % of the best MB/s).

## Outcome

Wall time, throughput, Series and Slices vs the manifest (819 635 Slices), status
counts, exclusions by reason, order keys, odd geometry, Cache size on `D:`, spot-check
(`notebooks/spot-check-cache.ipynb`) findings.

## Conclusion
