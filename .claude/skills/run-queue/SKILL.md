---
name: run-queue
description: Start, stop, extend or restart the run queue of training and labelling jobs on GPUs 1–3. Use after a server reboot or container restart, when queueing an experiment or labelling pass, or when a queued job stopped or failed.
---

# Run queue

The queue (`configs/queue/<name>.yaml`, default `main`) runs on the **Windows host**, in the Prep Env; each job is one `docker compose run` of the `train` or `label` service (ADR-0012). Usage and exit codes: `python scripts/run_queue.py --help`. A Container Agent has no Docker CLI: it edits and commits the queue file, then hands the command below to the developer or the Host Agent.

## Restart after a reboot or container restart

Nothing starts on its own. After a reboot:

1. Start Docker Desktop and wait until `docker info` answers.
2. Ask on the server whether GPUs 1–3 are free (`nvidia-smi`).
3. From `D:\Vachuskuv_pruser\RSNA` in PowerShell:
   ```powershell
   conda activate D:\Vachuskuv_pruser\envs\rsna-prep
   python scripts/run_queue.py            # or --queue configs/queue/<name>.yaml
   ```
   Finished jobs are skipped; the interrupted one resumes (training at its last saved step, refilling the RAM Cache first; labelling at its next batch); the rest follow.
4. If the development container is also running, leave its `/ram-cache` empty while the queue trains (two RAM Caches, ADR-0012).

Done when the console shows `job N of M start:` for the job that was interrupted.

## Add jobs

Append `- train: configs/exp/NNN-slug.yaml` or `- label: configs/labels/<version>.yaml` (optional `args: [...]`, never `--gpus`/`--device`) to the queue file and commit. Smoke-test a new training config first (`.claude/rules/configs.md`). Changing a finished job's `args` makes it a new job; changing its config file's contents does not, so give a changed config a new name.

## Stop, then read what happened

- Stop the current job and the queue: `touch checkpoints/<experiment id>/STOP` (training), `docker stop rsna-queue-job`, or Ctrl-C in the queue's console. The job saves and exits 3 (labelling loses only the batch in flight); the queue exits 3. Rerun the command to continue. Use `docker stop`, not `docker restart`, on the job container (ADR-0012).
- `logs/queue-<name>.log`: each job's start, skip, finish, stop or failure with exit code and the job's own log (`logs/<experiment id>.log` or `logs/derive-labels-<version>.log`).
- `logs/queue-<name>.state.json`: the finished jobs. Remove a job's entry to run it again.
- A failed job stops the queue (exit 1). Read its log, fix the cause, rerun. Exit code 125 means Docker refused to start the job, usually a leftover `rsna-queue-job` (`docker ps -a`; `docker stop` it if a job still runs there unattended). A refused config change (training exit 1) means the queue file points at an edited config of a started run: give the change a new experiment id.
