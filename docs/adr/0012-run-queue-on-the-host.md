# The run queue runs on the host, one container per job, and never restarts on its own

Milestones 7 and 8 plan more GPU time than anyone can watch: training experiments and labelling passes back to back, on a shared server that gets restarted. A queue (`configs/queue/<name>.yaml`, `scripts/run_queue.py`, `rsna.run_queue`) runs them in order, and one command brings it back after a stop, a crash or a reboot.

**Decision** (milestone 7 ticket 03, 2026-10-07):

- **The queue runs on the host, in the Prep Env, and each job is one `docker compose run --rm` of its service.** Labelling needs the `label` image (vLLM) and training the `train` image (ADR-0006), and neither container has the Docker CLI, so nothing inside a container could start both. The runner is torch-free, so the Prep Env imports it.
- **GPUs 1–3, jobs take turns.** Training gets `--gpus 1,2,3` with `CUDA_DEVICE_ORDER=PCI_BUS_ID` (nvidia-smi's indices), labelling keeps the `label` service's GPU 3. GPU 0 belongs mainly to other users. The queue refuses `--gpus` / `--device` in a job's arguments.
- **Each training job refills the RAM Cache first** (`copy_cache_to_ram.py && exec train.py` in the same container): a new container starts with an empty `tmpfs` (ADR-0010). The refill costs ~6 min per job, small beside a multi-hour run. `exec` hands the container's signals to `train.py`, so `docker stop` and Ctrl-C save a checkpoint.
- **Recovery lives in the jobs.** Training resumes at its saved step and labelling per batch when the same command reruns. The queue records only which jobs finished (`logs/queue-<name>.state.json`, keyed by kind, config and arguments) and starts at the first unfinished one.
- **Exit 0 means finished.** `scripts/train.py` exits 3 (`rsna.run_queue.EXIT_STOPPED`) when it stops before finishing, so a `STOP` file, `docker stop` or Ctrl-C stops the queue instead of being counted as done. Any other non-zero code fails the queue, and the message names the job's log.
- **The queue never restarts by itself**: no Docker restart policy, no task at logon. Unattended GPU jobs coming back after a reboot can surprise other users of the shared server, and a crash loop would go unseen. After a restart the developer, or the Host Agent, reruns one command (`.claude/skills/run-queue/`).
- **One job container at a time, named `rsna-queue-job`.** Docker refuses a second container of that name, so two queue runners cannot train at once, and `docker stop rsna-queue-job` finds the job.

**Considered options**:
- *Run the queue inside the Training Container*: the RAM Cache would be filled once and shared by every job, but labelling jobs could not start, and the queue would die with the container it should recover from.
- *A long-lived job container with `docker exec` per job*: keeps one RAM Cache for consecutive training jobs, but adds a container lifecycle to manage (start, health, which one is current) for ~6 min saved per job.
- *Restart policy `unless-stopped` or a Windows logon task*: recovery with zero commands, rejected for the reasons above.

**Consequences**: a job container's `tmpfs` is a second RAM Cache beside the one in a running development container: 2 × 51 GB plus the `shm` in use, inside the VM's ~283 GB. Leave the development container's `/ram-cache` empty (or stop that container) while the queue trains. Training in the development container by hand while the queue runs would compete for GPUs 1–3; use GPU 0 only with its users' agreement. The Docker Desktop console behaviour on Windows (Ctrl-C reaching the job through `docker compose run -T`) is verified by the ticket's demo, not by the test suite.
