# RSNA Knee

Vocabulary for the RSNA Knee Abnormality Detection project. Glossary only; decisions live in `docs/adr/`.

## Language

**Study**:
One patient's knee MRI session, identified by `StudyInstanceUID`. The unit of prediction and of every row in `train.csv` / `submission.csv`.
_Avoid_: exam, scan, case, patient

**Patient**:
The person a Study belongs to, identified by the `PatientID` header tag (Series header table). Only CV folds use it: all Studies of one Patient share a fold. Never a synonym for Study.
_Avoid_: subject

**Series**:
One MRI acquisition within a Study, identified by `SeriesInstanceUID`; a stack of Slices with one plane and one contrast.
_Avoid_: sequence, volume, scan

**Slice**:
One 2-D image in a Series, stored as one `.dcm` file identified by `SOPInstanceUID`.
_Avoid_: image, frame, file

**Finding**:
One of the twelve binary targets (ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture).
_Avoid_: label (use only for the 0/1 value), class, condition, abnormality

**Labelled Study**:
A training Study whose twelve Findings were annotated by the organisers.
_Avoid_: gold, ground-truth study

**Report-only Study**:
A training Study with a free-text radiology Report but no annotated Findings; its labels, if any, are derived.
_Avoid_: unlabelled, weak

**Report**:
The free-text radiology report in `train.csv`, in one of several languages. Training-time only; absent at test time.

**Report Status**:
What a Report says about one Finding: `present`, `absent`, `uncertain` (hedged, such as "possible" or "cannot be excluded") or `not mentioned`. Read by the local labeller model against the Finding definitions, not decided per Report by whoever reads it; every status but `not mentioned` comes with a short evidence phrase, kept only under `cache/`. A Report with no valid answer after the retries gets `uncertain` on every Finding, without evidence.
_Avoid_: mention, extraction result

**Derived Label**:
A 0/1 value for a Finding produced from a Report's Report Status rather than by annotation, for a Report-only Study only: `present` → 1, `absent` and `not mentioned` → 0. An `uncertain` status yields no Derived Label (weight 0). A Derived Label version is named by its labeller config (`configs/labels/<version>.yaml`), which fixes this mapping and may give a Finding weight 0 on every Report-only Study; it is written as the Training Target version of the same name, in which Labelled Studies keep their annotation.
_Avoid_: pseudo-label, silver label

**Dev split** / **Locked split**:
The two halves of the Labelled Studies (29/29), rebuilt from the Study table and a seed, never stored. Derived Labels are tuned freely against the dev split; the locked split is scored once per Derived Label version, and that score is appended to the locked ledger in `cache/derived-labels/`.
_Avoid_: validation set, test set (both mean something else here)

**Training Target**:
The per-Finding value in [0, 1] and weight a Study is trained against: from the annotation for a Labelled Study, from Derived Labels for a Report-only Study. A weight of 0 means the Finding is not trained on for that Study. A Study with neither (a Report-only Study before any Derived Label exists) has every weight 0. One named, immutable version of the whole set is what a config refers to.
_Avoid_: label (keep it for the 0/1 value), target table, y

**External check**:
The score of a trained model on the Labelled Studies held out of its training, against their annotations: macro ROC AUC over the 12 Findings. Distinct from CV, which scores against Training Targets that may be Derived Labels. It is the yardstick for comparing Training Target versions, since CV against different versions does not compare.
_Avoid_: test set, validation, holdout score

**Noise floor**:
The spread of a score when only the training seed changes, for a fixed config. A difference smaller than the noise floor does not separate two configs.
_Avoid_: variance, error bar (unless one is actually computed)

**Finding proxy**:
A Finding predicted with another Finding's probability instead of its own head's, set per experiment (`predict.proxies`). It applies wherever predictions are scored against annotations or written: the External check and the Submission. Used for a Finding the Training Targets never weight (Synovitis in `derived-v0`).
_Avoid_: surrogate, fallback (that is the per-Study constant for a Study with no usable Series)

**Series Descriptor**:
The per-Series metadata in `train_series.csv` / `test_series.csv`: `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane`.

**Raw Data**:
The 570 GB DICOM download exactly as Kaggle ships it. Single copy on `Z:`, apart from the Raw Data sample.
_Avoid_: dataset (ambiguous with Cache)

**Cache**:
The preprocessed, resized uint8 arrays on `D:\...\RSNA\cache` that training reads. Derived from Raw Data by the preprocessing pass.
_Avoid_: processed data, tensors

**Raw Data sample**:
A size-capped copy (≤ 1 GB) of a few Studies of Raw Data in `cache/raw-sample/`, keeping the Raw Data layout; the only DICOM the Training Container can read. The one exception to hard rule 1. Its `reference/` directory holds pydicom's test files for the transfer syntaxes the Raw Data lacks; those are not Raw Data.
_Avoid_: sample data, test data

**Preprocessing Pass**:
The one-time job that decodes Raw Data into the Cache. Runs in the Windows prep env.

**Prep Env**:
The Windows conda environment used for download and the Preprocessing Pass.

**Training Container**:
The Docker (Linux) container used for training and inference development.

**Host Agent**:
The Claude Code session running on Windows. The only agent that can reach `Z:`, the Prep Env and the git remote.
_Avoid_: main agent, outer agent

**Container Agent**:
The Claude Code session running inside the Training Container; drives training and inference. It shares only committed files with the Host Agent.
_Avoid_: inner agent, docker agent

**Run queue**:
The committed, ordered list of jobs (`configs/queue/<name>.yaml`), each one training experiment or one labelling pass, that `scripts/run_queue.py` runs one after another on GPUs 1–3 from the host. A job is finished, stopped (resumable) or failed.
_Avoid_: pipeline, schedule, batch (a batch is Studies per step)

**Kaggle Runtime**:
The Kaggle notebook image a Submission runs in: offline, fixed library versions. The Training Container matches its torch and CUDA versions.
_Avoid_: Kaggle environment, Kaggle image (ambiguous with our own image)

**Submission**:
A `submission.csv` produced by a Kaggle notebook: one row per test Study, one probability per Finding.
