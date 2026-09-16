# RSNA Knee

Vocabulary for the RSNA Knee Abnormality Detection project. Glossary only; decisions live in `docs/adr/`.

## Language

**Study**:
One patient's knee MRI session, identified by `StudyInstanceUID`. The unit of prediction and of every row in `train.csv` / `submission.csv`.
_Avoid_: exam, scan, case, patient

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

**Derived Label**:
A 0/1 value for a Finding produced from a Report rather than by annotation.
_Avoid_: pseudo-label, silver label

**Series Descriptor**:
The per-Series metadata in `train_series.csv` / `test_series.csv`: `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane`.

**Raw Data**:
The 570 GB DICOM download exactly as Kaggle ships it. Single copy on `Z:`.
_Avoid_: dataset (ambiguous with Cache)

**Cache**:
The preprocessed, resized uint8 arrays on `D:\...\RSNA\cache` that training reads. Derived from Raw Data by the preprocessing pass.
_Avoid_: processed data, tensors

**Preprocessing Pass**:
The one-time job that decodes Raw Data into the Cache. Runs in the Windows prep env.

**Prep Env**:
The Windows conda environment used for download and the Preprocessing Pass.

**Training Container**:
The Docker (Linux) container used for training and inference development.

**Submission**:
A `submission.csv` produced by a Kaggle notebook: one row per test Study, one probability per Finding.
