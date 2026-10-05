# Training Container

Base image: `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, pinned by digest, to match the Kaggle Runtime's torch 2.10.0+cu128 (ADR-0006; CUDA <= 12.8 is mandatory, see `docs/environment.md`). Library versions shared with the Kaggle Runtime are pinned to `kaggle-runtime.txt`. Claude Code comes from the native installer at a pinned version; no Node.

Mounts `D:\Vachuskuv_pruser\RSNA` at `/workspace` and nothing else. Never a share-drive path (see `docs/adr/0003`). Named volumes `rsna-claude-config` and `rsna-shell-history` hold only rebuildable tool state (the Claude login and config, shell history). The image and the repo hold no secrets; the running container holds the Claude credential (ADR-0007).

`tests/test_container_definition.py` guards these decisions in the default suite.

## Files

- `Dockerfile`: base image, system tools (git, curl, jq, ripgrep, procps, less, and g++, which `torch.compile` needs), torchvision from the cu128 index, the pip requirements, the NVML hook, ruff, system git config (`safe.directory /workspace`, `core.fileMode false`, the Container Agent's identity), Claude Code, the pre-commit hook environments. User `ubuntu` (UID 1000, from the base image). `RSNA_ENV=container`; `HF_HOME` and `TORCH_HOME` under `cache/pretrained/`, so downloaded weights persist on `D:`. The `rsna` package is imported from `/workspace/src` via `PYTHONPATH`; nothing from the repo is copied in (`.dockerignore` at the repo root admits only the files the build copies).
- `label.Dockerfile`: the label image (below).
- `compose.yaml`: the `train` service. All GPUs, 64 GB shared memory, memlock unlimited, init, TTY, user `ubuntu`, working directory `/workspace`, a 2 min stop grace period. The repo bind mount, the two `rsna-*` named volumes, and a 70 GB `tmpfs` at `/ram-cache` for the Cache in RAM (below). The `jupyter` service copies all of that (a YAML merge of `train`) and adds JupyterLab on `127.0.0.1:8888`, behind the `jupyter` profile. The `label` service, behind the `label` profile, uses its own image (below).
- `requirements.txt`: loose list. Edit this to add a package, then rebuild and refreeze the lock. torch and torchvision are never listed here. The DICOM decoders (`pylibjpeg`, `-libjpeg`, `-openjpeg`) are pinned to the Prep Env's versions and are not in the Kaggle Runtime, so the Submission notebook needs their wheels uploaded as a Kaggle dataset. JupyterLab and its `jupyter-lsp` are the only packages exempt from the Kaggle Runtime's versions, because they never run in the Submission notebook; they resolve to the newest JupyterLab that fits Kaggle's `jupyter_server` 2.12.5 (4.5.11 on 2026-09-24).
- `requirements.lock.txt`: `pip freeze` inside the built image (torch, torchvision and torchaudio excluded), used as a pip constraints file on the next build. The build also uses `kaggle-runtime.txt` as constraints and re-requests the base image's own packages, so every package the Kaggle Runtime also has ends up at Kaggle's version.
- `wsl_nvml_first.py` + `.pth`: installed into the image's site-packages; initialises NVML at every Python start, because the first `cuInit` segfaults with all four GPUs visible otherwise (`docs/environment.md`). Do not remove it without rerunning the check with four GPUs.
- `kaggle-runtime.txt`: `pip freeze` plus environment header from a Kaggle GPU notebook, 2026-09-24, token lines removed. Source of truth for version pins.

## Start a shell

From the repo root, in PowerShell or Git Bash:

    docker compose -f env/docker/compose.yaml run --rm train

The first run builds the image `rsna-train:dev`. Then check the container:

    python scripts/check_container.py

It prints CUDA, write access to `/workspace`, read speed, NCCL and DICOM decode as Markdown, and exits 1 if a check fails (`--help` lists the sections; `--sections decode` runs the quick one).

## Copy the Cache into RAM (start of every session)

Training reads the Cache version from `/ram-cache` (a 70 GB `tmpfs`, `ram_cache` in the `container` profile of `configs/paths.yaml`), not from the `D:` bind mount. `D:` stays the master copy. The `tmpfs` is emptied whenever the container stops, so after every start, before training, in a container shell:

    python scripts/copy_cache_to_ram.py

It copies Cache v1 (`s256-mmpad-p005-995`, ~54 GB; `--version` picks another) from `/workspace/cache`, checks every file against the Cache index and `params.json`, and writes a completion marker last. Rerunning it copies only missing or size-mismatched files, so an interrupted copy is resumed by running it again. `--measure-read` then times one read of every array. If the copy is missing or incomplete, training still runs: it reads from `D:` and logs a warning naming this script.

The cap plus the 64 GB `shm_size` must leave room for the run in the WSL VM's ~283 GB with no swap; a 384² Cache (~118 GB) needs a larger cap. Only bytes written to the `tmpfs` use memory. The `jupyter` service gets its own, empty `tmpfs`; do not fill both at once. `docker stop` gives the run 2 min (`stop_grace_period`) between SIGTERM and SIGKILL to save a checkpoint.

## Start the Container Agent

From a shell in the container (above):

    claude --dangerously-skip-permissions

Bypass mode, allowed because the service runs as `ubuntu` (ADR-0007). Add `--continue` to resume the last session. The first time only: run `/login`, open the printed URL in a browser on the host, and if the callback page fails, paste the code at the `Paste code here if prompted` prompt. The login, settings, history and auto memory live in the `rsna-claude-config` volume, so they survive `docker compose down` and `run --rm`; deleting that volume means logging in again. Host-installed plugins (such as `mattpocock-skills`) are not in the container; install them once inside it and they persist in the same volume. The Container Agent's memory and history are separate from the Host Agent's; the two share only what is committed.

Claude Code is pinned at the Dockerfile's `CLAUDE_CODE_VERSION` with `DISABLE_AUTOUPDATER=1`. To upgrade it, change the version and rebuild. The binary lives in the image, not the volume. The installer script itself is fetched at build time and is not pinned; the build checks that it installed the pinned version. The volume copies the image's `/home/ubuntu/.claude` only when it is first created. Later image changes to that directory stay hidden until the volume is deleted.

### git inside the container

- Commits are authored as `Vachuska (Container Agent)`, so the log shows which side made each one.
- The Container Agent commits and never pushes: the container has no git credential, and `GIT_TERMINAL_PROMPT=0` makes `git push` fail at once. The Host Agent pushes from Windows.
- Never run git on the host and in the container at the same time; they share one `.git`.
- The container ignores `.git/hooks/`: `pre-commit install` on Windows writes a CRLF bash script there that Linux cannot run. The image's system git config sets `core.hooksPath` to its own LF hook (`git-hooks/pre-commit`), which runs the same `.pre-commit-config.yaml`. Windows keeps using `.git/hooks/`. The hook's environments (nbstripout, ruff) are built into the image from `.pre-commit-config.yaml`, so after changing that file, rebuild the image. `ruff` on `PATH` (for the post-edit hook in `.claude/settings.json`) is a standalone binary at the pre-commit revision.
- Shell history is kept in the `rsna-shell-history` volume.

## Work from VS Code (long-lived container)

The day-to-day way: one long-lived container, started and stopped from Docker Desktop, with VS Code attached to it.

1. Once, and again after every image rebuild (the old container keeps the old image), from the repo root:

       docker compose -f env/docker/compose.yaml up -d train

   This creates `rsna-train-1` with every compose setting (GPUs, the one bind mount, the `rsna-*` volumes, user `ubuntu`).
2. Start and stop it with ▶ / ■ under Containers → `rsna` → `train` in Docker Desktop. Stop/start keeps the same container and its settings. Never use Run on the `rsna-train:dev` image in Docker Desktop: that makes a container with no GPUs, no bind mount and no volumes, and its work is lost when it is deleted.
3. In VS Code, open the repo folder `D:\Vachuskuv_pruser\RSNA` and choose **Reopen in Container** (the pop-up, or Ctrl+Shift+P → **Dev Containers: Reopen in Container**). `.devcontainer/devcontainer.json` holds no container settings of its own. It points VS Code at the compose `train` service, so VS Code starts `rsna-train-1` if it is stopped and opens `/workspace` in it. It adds no mounts or ports; `tests/test_container_definition.py` guards that. Closing VS Code leaves the container running (`shutdownAction: none`), so a training run survives; stop it in Docker Desktop. The first reopen installs the Python extensions inside the container, and may recreate the container once. Nothing is lost if it does: data is on the bind mount and the login is in the volume. **Attach to Running Container…** → `rsna-train-1` also works.
4. Terminals (Ctrl+`) run inside the container as `ubuntu`. Start the Container Agent there with `claude --dangerously-skip-permissions --continue`. **Reopen Folder Locally** goes back to Windows.

**Before the first attach**, the VS Code user settings (of the profile you use) must contain:

    "dev.containers.gitCredentialHelperConfigLocation": "none",
    "dev.containers.copyGitConfig": false,
    "dev.containers.dockerCredentialHelper": false,
    "dev.containers.forwardWSLServices": false

By default, attaching writes a git credential helper into the container that forwards to the Windows GitHub login, and copies the Windows `~/.gitconfig` in. That would let the Container Agent push in bypass mode and would replace its commit identity (ADR-0007). Check after attaching, in a container terminal: `git config --get-all credential.helper` prints nothing, and `git config user.name` prints `Vachuska (Container Agent)`.

VS Code installs its server into `~/.vscode-server` in the container's own filesystem. It is reinstalled automatically after the container is recreated.

## Start JupyterLab

From the repo root:

    docker compose -f env/docker/compose.yaml up jupyter

Naming the service turns on its `jupyter` profile; a plain `up` or `run train` never starts it. Open the `http://127.0.0.1:8888/lab?token=...` URL printed in the log, in a browser on this server. The port is published on the host's loopback only, so nothing on the network can reach it, and the token is a fresh random one on every start (never committed). With `up -d`, read the URL with `docker compose -f env/docker/compose.yaml logs jupyter`. Stop it with Ctrl+C, or `docker compose -f env/docker/compose.yaml rm -sf jupyter`; a plain `down` skips services whose profile is off.

It runs as `ubuntu` in the same image, with the same mounts and GPUs as `train`, and starts in `/workspace`.

## Run a notebook headless

In a container shell, the way a notebook is run headless (the Submission notebook's own command, with its bundle and the `raw-sample` profile, is in its first cell):

    jupyter nbconvert --to notebook --execute --inplace notebooks/NAME.ipynb

Kaggle's nbconvert 6.4.5 runs the notebook through nbclient 0.5.13 and ipykernel 6.17.1, the Kaggle Runtime's versions, and writes the outputs back into the file (`--output OTHER.ipynb` keeps the original). The exit code is non-zero if a cell raises. From the host, in one line: `docker compose -f env/docker/compose.yaml run --rm train jupyter nbconvert --to notebook --execute --inplace notebooks/NAME.ipynb`. `jupyter execute` from nbclient 0.5.13 runs a notebook but cannot write its outputs. The pre-commit hook strips outputs on commit.

## Label image (Derived Labels)

The `label` service runs the local LLM that reads the Reports (milestone 6). It has its own image, `rsna-label:dev` from `label.Dockerfile`, so the training image stays matched to the Kaggle Runtime (ADR-0006).

- Base: `vllm/vllm-openai:v0.11.0`, pinned by digest. It is the last vLLM release whose official image is built on CUDA 12.8 (12.8.1, torch 2.8.0+cu128). From v0.11.1 on the images are CUDA ≥ 12.9, which driver 573.24 rejects (hard rule 4). The build asserts `torch.version.cuda == '12.8'`. On 2026-10-05, vLLM 0.11.0 from PyPI (the same torch, transformers < 5) ran `smoke_llm.py` on GPU 3 of this machine under WSL2, with Qwen3-0.6B and gpt-oss-20b. gpt-oss-20b runs on the A5000 through vLLM's Marlin MXFP4 kernels (weight-only, no native FP4): 13.7 GiB of weights, KV cache for 18 contexts of 6144 tokens, 47 tok/s alone and 426 tok/s with 16 at once, every answer valid JSON. The image itself was not built in that check. The base image is ~12 GB compressed; budget for it in the Docker disk (`docs/environment.md`).
- Adds pandas and pyarrow at the Training Container's versions, the NVML hook (`wsl_nvml_first.*`; vLLM's engine process initialises CUDA too), and user `ubuntu` (UID 1000). `ENTRYPOINT []`, so the service starts a shell, not vLLM's API server. Nothing listens on a port. Usage statistics and telemetry are off. vLLM's and Triton's compile caches go to `cache/vllm/` on `D:`, so the second load is faster.
- The service is behind the `label` profile and binds the repo at `/workspace` only, with no Cache in RAM and no named volumes. It sets `CUDA_VISIBLE_DEVICES=3`, so training keeps GPUs 0–2. Never set it empty (hard rule 9). It sees all GPUs (`gpus: all`), so the index is the host's.
- vLLM 0.11.0 does not cap transformers. The image was built in October 2025, before transformers 5. With transformers 5.x, vLLM 0.11.0 fails to load the tokenizer (`all_special_tokens_extended`, seen in the PyPI check above). So never let a pip install upgrade transformers in this image.

Build it, then start a shell (from the repo root, PowerShell or Git Bash):

    docker compose -f env/docker/compose.yaml build label
    docker compose -f env/docker/compose.yaml run --rm label

Inside, fetch each candidate once and smoke-test it:

    python scripts/fetch_llm.py --model Qwen/Qwen3-32B-AWQ
    python scripts/fetch_llm.py --model openai/gpt-oss-20b
    python scripts/smoke_llm.py --model Qwen/Qwen3-32B-AWQ 2>&1 | tee logs/smoke-qwen3-32b-awq.log
    python scripts/smoke_llm.py --model openai/gpt-oss-20b 2>&1 | tee logs/smoke-gpt-oss-20b.log

`fetch_llm.py` writes the weights to `weights/llm/<org>__<name>/` (git-ignored) and writes a record beside them last (`<org>__<name>.json`: repo id, the resolved commit, a sha256 per file, one hash over them). A recorded model is never downloaded again. `--verify` rehashes the files against the record. `smoke_llm.py` loads the model with a 6144-token context and answers one invented Report, alone and as a batch of 16. It prints a Markdown row: load time, GPU memory held (vLLM claims `--gpu-memory-utilization`, 0.92, of the GPU), tokens/s alone and batched, and how many answers were valid JSON. For the model's own size and the KV cache, read vLLM's `Model loading took` and `Maximum concurrency for 6,144 tokens` lines in the log. To use another GPU: `docker compose -f env/docker/compose.yaml run --rm -e CUDA_VISIBLE_DEVICES=2 label`.

## Rebuild and refreeze the lock

After editing `requirements.txt` or the `Dockerfile`:

    docker compose -f env/docker/compose.yaml build train
    docker compose -f env/docker/compose.yaml run --rm -T train sh -c "{ head -n1 env/docker/requirements.lock.txt; pip freeze --exclude torch --exclude torchvision --exclude torchaudio --exclude rsna; } > /tmp/lock && mv /tmp/lock env/docker/requirements.lock.txt"

If a new package's dependencies conflict with the old lock, reset the lock to its header line, build, and refreeze. Commit both files together.
