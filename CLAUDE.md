# RSNA Knee Abnormality Detection

Kaggle competition entry (solo). Predict per-study probability of 12 findings from knee MRI DICOM series.
Final submission deadline: **2026-10-22 23:59 UTC**. Metric: macro-averaged ROC AUC over the 12 labels.

## Read first

- `docs/PLAN.md`: current milestone, next steps, open questions. Update it when state changes.
- `docs/competition/README.md`: submission constraints (notebook-only, 9 h, no internet). Read before touching inference code.
- `docs/environment.md`: the machine, drives, Docker, CUDA ceiling, measured disk speeds.
- `CONTEXT.md`: vocabulary (Study / Series / Slice / Finding / Cache). Use these words exactly.
- `docs/adr/`: why the architecture is the way it is. Check before proposing to change it.

## Hard rules

Each one has cost hours or broken the machine. Details and reasons in `docs/environment.md`.

1. **Raw data lives only on `Z:\Student\2025_Vachuska\RSNA\data`.** It is 570 GB and does not fit on `D:` (211 GB free). Never copy, download, or extract it to `D:` or `C:`. One named exception: the **Raw Data sample** in `cache/raw-sample/` (the 3-Study test placeholder plus 2–3 train Studies, 0.65 GB, **hard cap 1 GB**), copied once by the Host Agent from manifest Slice paths so the container can test DICOM decoding and run the Submission notebook end to end. It is not permission to copy anything else.
2. **Never enumerate the dataset tree** (`glob`, `os.walk`, `rglob`, `find`) on `Z:`. Build every path from `train_series.csv` / `test_series.csv`. 820k files at 305 stat/s is 45 min just to list.
3. **The container never sees `Z:`.** Bind-mount only `D:\Vachuskuv_pruser\RSNA`. A `Z:` mount fails silently as an empty directory. Named volumes (prefixed `rsna-`) for rebuildable tool state such as the Claude login are allowed (ADR-0007); data never lives only in a volume.
4. **Docker images must be CUDA ≤ 12.8.** Driver 573.24 rejects CUDA ≥ 12.9 and we have no admin to update it.
5. **`KAGGLEHUB_CACHE` must point at `Z:` before any download**; the default is on `C:` (19 GB free).
6. **Decode DICOM once** into `cache/` (local uint8 arrays); training reads only the cache.
7. **`F:` is off-limits** (belongs to someone else). `C:` is the system drive, nearly full.
8. **`Report` is never an inference input.** It exists only in `train.csv`; use it for training-time label derivation only.
9. **`CUDA_VISIBLE_DEVICES` is never set to an empty value in the Training Container.** With no GPU visible, a torch backward pass aborts the interpreter. To limit GPUs, name them (`CUDA_VISIBLE_DEVICES=0`); to use all of them, leave it unset. The test suite refuses to start with it empty.

## Two environments

- **Windows conda env** (`env/windows-prep/`): download and one-time preprocessing. The only thing that touches `Z:`.
- **Docker container** (`env/docker/`): all training and inference development. Linux, 4× A5000, NCCL.

Code that runs in both must not assume either OS; paths come from `configs/paths.yaml`, never hard-coded. `data/` and `preprocess/` import no `torch` at module level so the Prep Env can import them; `models/` and `train/` import it inside the functions that need it.

## Finding code

Every concern has exactly one home, listed here. **Read this index first and open only the owning module**; search the tree only if the index has no entry, and then add one. When you create a module, add its line here in the same commit (`tests/test_index.py` fails otherwise). When you find logic living outside its home, move it rather than extend it. Keep this table flat until ~30 rows; then move a package's rows into a `CLAUDE.md` inside that package and leave one row here pointing at it.

| Concern | Home | Entrypoint |
|---|---|---|
| Paths, config loading, env profile (`windows` / `container` / `kaggle` / `raw-sample`, the Kaggle stand-in on the Raw Data sample), incl. `weights` (pretrained encoder files) | `src/rsna/config.py` | reads `configs/paths.yaml` |
| Reading `train.csv` / `*_series.csv` / `test.csv` / the `sample_submission.csv` header, Study/Series tables, Labelled prevalence, CV folds | `src/rsna/data/tables.py` | |
| Raw Data manifest: the one enumeration of `Z:`, parquet in `cache/`, verification against the Series table | `src/rsna/preprocess/manifest.py` | `scripts/build_manifest.py` |
| Raw Data access: building Slice paths from the manifest, listing one Series directory where there is no manifest (Kaggle test set; never on `Z:`), DICOM decode, which compressed transfer syntaxes lack a decoder | `src/rsna/data/raw.py` | |
| Raw Data sample: choosing its Studies, the capped idempotent copy into `cache/raw-sample/`, its index | `src/rsna/preprocess/raw_sample.py` | `scripts/copy_raw_sample.py` (Host Agent, Prep Env) |
| DICOM tag dump: per-tag Slice presence over the Raw Data sample, verdicts for the tags the transform reads, Markdown for `docs/competition/dicom-tags.md` | `src/rsna/preprocess/tag_dump.py` | `scripts/dump_tags.py` (inside the container) |
| Slice header inspection: declared vs actual PixelData length of single Slices beside a sibling of the same Series, 8-/16-bit readings of half-length data (ticket 12 of milestone 4) | `src/rsna/preprocess/slice_headers.py` | `scripts/inspect_slices.py` (Prep Env against `Z:`, or container against the Raw Data sample) |
| Series header table: one header per Series (first Slice, no pixel data, thread pool) → `series_headers.parquet` beside the manifest (`PatientID`, `Laterality`, `BodyPartExamined`, `PatientPosition`, `ImageOrientationPatient`), report on patients with several Studies, `Laterality` and per-plane axis alignment with patient left–right | `src/rsna/preprocess/series_headers.py` | `scripts/read_series_headers.py` (Host Agent, Prep Env against `Z:`; or container against the Raw Data sample) |
| Cross-environment check: one array hash per Series of the Raw Data sample after the transform, the committed text form (`env/windows-prep/raw-sample-hashes.tsv`, the Training Container's), comparison | `src/rsna/preprocess/sample_hashes.py` | `scripts/hash_raw_sample.py` (container writes, Prep Env `--check`s) |
| Per-Series transform shared by the Preprocessing Pass and inference: Slice order, exclusions, Rescale/`MONOCHROME1`, intensity, resize and pad to uint8 at the parameter object's size, Series record (ADR-0008); decoding stays in `raw.py` | `src/rsna/data/transform.py` | |
| Cache format: version directory named from the transform parameters, `params.json`, atomic `.npy` writes, memory-mapped reads, per-Series records (resume), Series index and exclusions table; Cache in RAM (idempotent copy to the `ram_cache` root, completion marker, resolver with fallback to `D:`) | `src/rsna/data/cache.py` | `scripts/copy_cache_to_ram.py` (inside the container, after every start) |
| Training Targets: schema (value + weight per Finding, `source`), validation against the Study table, named immutable versions in `cache/targets/`, per-column differences between two versions, the Labelled-only builder; `write_targets` is milestone 6's interface | `src/rsna/data/targets.py` | `scripts/build_targets.py` |
| Study Dataset and the determinism contract: Series choice (`ok` only, ≤ 8, one per Series Descriptor type first), uniform resampling to K Slices, uint8 `(N, K, H, W)` items, collate with Series mask (ADR-0009), epoch order from (seed, epoch) cut into global batches from a step and shared out over DDP ranks, per-Study generator from (seed, epoch, Study); training draws (random Series choice, Slice jitter, `Augmentation` parameters, Study-level mirror axes from the Series header table) | `src/rsna/data/dataset.py` | |
| Data audit: Study/Series/Slice statistics for `docs/experiments/000-data-audit.md`, Markdown rendering | `src/rsna/data/audit.py` | `scripts/audit_data.py` |
| Download from Kaggle to `Z:` (`KAGGLEHUB_CACHE` guard, dry run), promotion to `data/raw` + local tables | `src/rsna/preprocess/download.py` | `scripts/download.ps1` (launcher: Prep Env + log) → `scripts/download.py`; then `scripts/download_finalize.py` |
| Preprocessing Pass: manifest → parallel (spawn process pool × Slice-reading threads), resumable per-Series transform → Cache, 1 % failure abort, throughput log in `logs/preprocess.log`, Cache verifier against the Series table | `src/rsna/preprocess/preprocessing_pass.py` | `scripts/preprocess.py` (Host Agent, Prep Env); `--verify` for the verifier |
| Derived Labels from Reports: Report language, the dev/locked split of the Labelled Studies (seeded, not stored), agreement with the annotations (confusion, sensitivity, specificity, κ, macro κ, its Markdown table) and the disagreeing (Study, Finding) pairs, the locked-score ledger in `cache/derived-labels/` | `src/rsna/preprocess/reports.py` | `scripts/derive_labels.py` |
| Report Statuses → Training Targets: the Report Status table (status + evidence per Finding, language, model, attempts, failure) and its validation, the labeller config `configs/labels/<version>.yaml` (model, revision, weights hash, definitions version, decoding, 0/1 mapping, weight-0 Findings, optionally `statuses:` an earlier version whose Report Status table it maps without labelling), the status → Training Target mapping of a Derived Label version (`annotation` kept for Labelled Studies, statuses from the config's model only), the mapped statuses that agreement compares with the annotations, rerun determinism (share of changed status cells), Derived Label prevalence on Report-only Studies beside the Labelled | `src/rsna/preprocess/report_status.py` | `scripts/derive_labels.py --config configs/labels/<version>.yaml`; `scripts/label_agreement.py` (dev agreement, `--rerun`, `--disagreements`); `scripts/write_derived_targets.py` (the Training Target version, `--score-locked` once) |
| Labelling run: Finding definitions (`configs/labels/definitions/<version>.yaml`, invented few-shot examples), the prompt and its hash, the answer JSON Schema and parsing, batches to an engine with repair-turn retries (failure → `uncertain` on every Finding), resumable parts of the Report Status table in `cache/derived-labels/<version>/` with a run record, throughput and status counts per Finding and language in `logs/derive-labels-<version>.log` | `src/rsna/preprocess/labelling.py` | `scripts/derive_labels.py --config configs/labels/<version>.yaml` (in the `label` service) |
| Local LLM for Derived Labels: fetching weights once into `weights/llm/` with a record (repo id, commit, sha256 per file, one hash), verifying against it, opening it in vLLM (per-family chat settings, greedy JSON-Schema answers, the final JSON after any reasoning) | `src/rsna/preprocess/llm.py` | `scripts/fetch_llm.py`, `scripts/smoke_llm.py` (in the `label` service) |
| Study model: 2.5D channels, timm encoder from a local weights file or the `tiny` test stand-in, bi-GRU + attention-MIL Series tokens, Series Descriptor embedding, Finding queries over Series tokens; fetching pretrained weights once | `src/rsna/models/study_model.py` | `scripts/fetch_weights.py` (inside the container, once) |
| Training: `config.py` (experiment config merged over `configs/base.yaml`, `???`, dump), `run.py` (DDP launcher over `--gpus` with `NCCL_CUMEM_ENABLE=0`, signal forwarding and per-rank thread limits, batch plan (micro-batch × accumulation per GPU count), summed gradients, run units over folds × seeds, loop with micro-batches of a fixed global batch, `last`/`best` checkpoints, clean stop on `STOP`/SIGINT/SIGTERM agreed by all ranks, resume and skip, refusal of a changed config or smoke overrides, unit history, per-epoch fold-validation predictions, OOF, the Labelled hold-out (`data.hold_out_labelled`) with each unit's `best` predictions on them, report with the seed spread and the external check, progress log in `logs/<experiment id>.log`), `inputs.py` (the one uint8 → float place), `augment.py` (applies the drawn augmentation on the GPU), `loss.py` (weighted BCE), `metrics.py` (macro AUC on Training Targets), `proxies.py` (Finding proxies, `predict.proxies`: a Finding predicted with another's probability in the external check and the Submission; changing them re-reports a finished run without training), `seeding.py` | `src/rsna/train/` | `scripts/train.py --config configs/exp/NNN-slug.yaml` |
| Prediction: test tables + Raw Data root → Submission table; parallel per-Series transform, pluggable predictor (constant per Finding, or the fold ensemble), per-Study fallback, decoding overlapped with the model, timing log, transform parameters from the bundled `params.json` | `src/rsna/infer/predict.py` | `notebooks/submission.ipynb` |
| Submission contract: validation against the `sample_submission.csv` header and `test.csv`, writing `submission.csv` | `src/rsna/infer/submission.py` | |
| Kaggle bundle: the code, decoder-wheel and checkpoints dataset folders (package, `configs/`, Cache `params.json`; wheels pinned in `env/docker/requirements.txt` for CPython 3.12 manylinux; each run unit's `best` model without optimizer state, the runs' Finding proxies, runs with differing model inputs or proxies refused), and on Kaggle finding an attached dataset by its marker and installing the wheels offline | `src/rsna/infer/bundle.py` | `scripts/build_bundle.py [--experiment <id>]` (inside the container) → `bundle/`; uploaded by `scripts/submit.py` (web-UI steps in notes 004 and 007) |
| Fold ensemble: the `Predictor` for `predict.py` from a checkpoints dataset (evaluation Series choice and K positions, fp16 on CUDA, one thread per GPU, mean of the units' probabilities, then the bundled Finding proxies) | `src/rsna/infer/ensemble.py` | `notebooks/submission.ipynb` |
| Submitting a candidate (host, Prep Env, the Kaggle token): which bundle datasets changed (folder content hash, `logs/submit.state.json`), new private dataset versions from the zips, the Submission notebook pushed at the bundle's commit (internet off, T4 ×2, original Kaggle Runtime), its run awaited, the code-competition submission or the clicks that do it, the latest scores; the `Kaggle` protocol and its `kaggle`-package client | `src/rsna/submit.py` | `scripts/submit.py [--dry-run]` (developer, host); the candidate flow: `.claude/skills/submit-candidate/` |
| Run queue: queue files of training and labelling jobs in order, one `docker compose run` per job on GPUs 1–3 (training refills the RAM Cache first), finished-job state and log, stop/failure stops the queue, the job scripts' stopped exit code and SIGTERM-as-Ctrl-C helper (ADR-0012) | `src/rsna/run_queue.py` | `scripts/run_queue.py` (Host Agent, Prep Env); queues in `configs/queue/`; restart after a reboot: `.claude/skills/run-queue/` |
| Per-experiment configs | `configs/exp/NNN-slug.yaml` | |
| Labeller configs (one per Derived Label version, named as the Training Target version) | `configs/labels/<version>.yaml` | |
| Prep Env definition: create script, loose yml, frozen lock | `env/windows-prep/` | `env/windows-prep/create.ps1` |
| Training Container definition: image, compose services, pip requirements + lock, Kaggle Runtime record; VS Code "Reopen in Container" (`.devcontainer/devcontainer.json`, points at the compose `train` service) | `env/docker/` | `docker compose -f env/docker/compose.yaml run --rm train` |
| Label image: vLLM 0.11.0 on CUDA 12.8, separate from the Training Container (ADR-0006); the `label` compose service (profile `label`, GPU 3, repo bind mount only) | `env/docker/label.Dockerfile` | `docker compose -f env/docker/compose.yaml run --rm label` |
| Training Container check: measurements (CUDA, write access to `/workspace`, bind-mount read speed, NCCL, DICOM decode of the Raw Data sample) and their Markdown report | `src/rsna/container_check.py` | `scripts/check_container.py` (inside the container) |
| Tests (fast, synthetic tensors; no Raw Data) | `tests/test_<module>.py` | `python -m pytest` |
| Experiment notes | `docs/experiments/NNN-slug.md` | template in `TEMPLATE.md` |

Other directories: `notebooks/` is for exploration and plots; the second time a cell is copied, it becomes a function in its home module. Outputs are stripped on commit. Prefix a notebook with `NNN-` only when it belongs to experiment `NNN`. `cache/`, `checkpoints/`, `submissions/` are large local artefacts, git-ignored and read-denied. `bundle/` (the Kaggle dataset folders) is git-ignored and rebuilt by `scripts/build_bundle.py`. `.scratch/` is the local issue tracker.

## Working conventions

- Coding conventions live in `.claude/rules/` and load when matching files are opened: `python.md` (style, comments, typing), `tests.md`, `configs.md` (experiment identity, config-only knobs), `torch.md` (seeding, layout, checkpoints), plus `inference.md` and `preprocess.md` (environment constraints). Each rule lives in exactly one file.
- Commit small and often; the deadline is close and experiments must be reproducible from a commit + config.
- Public LB chooses between finished candidates; 5-fold CV against the noise floor (training changes) or the external check (label changes) decides what is worth submitting. CV is scored against Derived Labels, the LB against annotations (ADR-0011).
- Procedures that span several tools live in `.claude/skills/`; single-script usage lives in that script's `--help`. Validate any submission file with the `validate-submission` skill; submit a finished candidate with the `submit-candidate` skill.

## Agent skills

### Issue tracker

Local markdown: issues and specs live as files under `.scratch/<feature>/` (git-ignored). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root, ADRs in `docs/adr/`. See `docs/agents/domain.md`.
