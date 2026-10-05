# 004 — Kaggle placeholder run

**Date**: pending (developer run, milestone 5 ticket 13)  **Config**: none (`notebooks/submission.ipynb`, constant predictor)  **Commit**: the `git_commit` printed by the notebook's first cell

Not an experiment: the first run of the Submission notebook in the Kaggle Runtime, against the
competition's 3-Study placeholder test set (spec stories 78–82). **Nothing is submitted to the
competition.** The predictor is a constant per Finding (the Labelled prevalence), so the output
scores AUC 0.5 by construction and fails check 4 of `validate-submission` (degenerate) by design.
Since milestone 5 ticket 14 the notebook needs a third dataset, the checkpoints, and a GPU: see
note 007 for the delta to these steps.

## Question

1. Do the decoder wheels (`pylibjpeg` 2.1.0, `pylibjpeg-libjpeg` 2.4.0, `pylibjpeg-openjpeg`
   2.6.0) install offline in the pinned Kaggle Runtime, and does pydicom then decode JPEG Lossless
   and JPEG 2000 through them?
2. What does decoding cost there: ms per Slice, CPUs, RAM, end-to-end time for 3 Studies? This
   is the first measured input to `docs/research/models.md` open question 1 (the 9 h budget).
3. Are the mount paths right: the competition data at `/kaggle/input/competitions/rsna-knee-abnormality-detection`
   (the newer layout; the old `/kaggle/input/rsna-knee-abnormality-detection` was the first guess)
   (`configs/paths.yaml`, profile `kaggle`) and the two bundle datasets under `/kaggle/input`?

## Local run in the Training Container (2026-10-02)

The same notebook on the Raw Data sample's 3 placeholder Studies, with the built bundle standing
in for `/kaggle/input` (profile `raw-sample`):

```
python scripts/build_bundle.py
RSNA_ENV=raw-sample RSNA_KAGGLE_INPUT=/workspace/bundle jupyter nbconvert --to notebook --execute --output-dir /tmp notebooks/submission.ipynb
```

Bundle: `rsna-knee-code` 29 files, 0.2 MB; `rsna-knee-wheels` 4 files, 5.4 MB. Notebook: decoders
OK (already installed in the image, so no pip run); 3 Studies, 15 Series, 557 Slices, 0 fallbacks,
11.9 s wall on 64 CPUs, 41.4 ms decode per Slice per worker. `validate-submission`: checks 1
(header), 2 (rows), 3 (values), 5 (filename) pass; 4 fails by design (constant predictor). The
slow test `tests/test_bundle.py::test_the_notebook_writes_a_valid_submission_from_the_bundle_on_the_raw_data_sample`
repeats this run.

## Developer steps (Kaggle web UI)

Uses your own Kaggle account; the containers hold no Kaggle credential. Both datasets stay
**private**.

### 1. Build the bundle (Training Container)

Commit first, so the bundle records a clean commit (otherwise it says `-dirty`). In the container,
from `/workspace`:

```
python scripts/build_bundle.py
```

It writes the folders `D:\Vachuskuv_pruser\RSNA\bundle\rsna-knee-code\` and
`D:\Vachuskuv_pruser\RSNA\bundle\rsna-knee-wheels\`, and beside them the files to upload,
`rsna-knee-code.zip` and `rsna-knee-wheels.zip` (Kaggle unpacks a zip and keeps its folder layout).
It prints the commit and the wheel versions. Do not re-zip the folders with Windows PowerShell's
`Compress-Archive`: it can write `\` into entry names, and on Kaggle the package layout is lost.

### 2. Create the two private datasets

For each of `rsna-knee-code` and `rsna-knee-wheels`:

1. https://www.kaggle.com/datasets → **+ New Dataset**.
2. Drop the `.zip` from step 1. Title: `rsna-knee-code` (resp. `rsna-knee-wheels`).
3. Visibility **Private**. **Create**.
4. When the upload finishes, open the dataset's **Data** tab and check the layout:
   `rsna-code-bundle.json`, `src/rsna/...`, `configs/paths.yaml`,
   `cache/s256-mmpad-p005-995/params.json` (resp. `rsna-wheels-bundle.json` and three `.whl`).

On a later rebuild: open the dataset → **New Version** → drop the new zip → **Create**. A
notebook keeps the dataset version it was saved with until you update its input.

### 3. Create the notebook

1. https://www.kaggle.com/competitions/rsna-knee-abnormality-detection → **Code** → **+ New
   Notebook** (this attaches the competition data).
2. **File** → **Import Notebook** → upload `notebooks/submission.ipynb` from the repo.
3. Right panel **Input** → **+ Add Input** → **Your Work** / **Datasets** → add `rsna-knee-code`
   and `rsna-knee-wheels`.
4. **Settings** (right panel, or the notebook's **⋮** menu):
   - **Accelerator**: GPU T4 x2 (the scoring hardware, so the CPU count and RAM match).
   - **Internet**: **off**.
   - **Environment**: **Pin to original environment**.
5. Rename the notebook, e.g. `rsna-knee-submission`.

### 4. Run it (do not submit)

1. **Run All** (interactive). Every cell must finish without an error; the last one shows the
   per-Study table.
2. Then **Save Version** → **Save & Run All (Commit)** → **Save**. When it completes, open the
   version's **Logs** and **Output** (`submission.csv`, `prediction-studies.csv`).
3. **Do not press Submit** (or "Submit to Competition") anywhere. Spec story 81: no submission
   until the predictions come from a trained model.

If a cell fails, run a new cell with `!ls /kaggle/input /kaggle/input/*` and paste that too: a
path other than `/kaggle/input/rsna-knee-abnormality-detection` for the competition data means
`configs/paths.yaml` (profile `kaggle`) needs the real one. Newer Kaggle notebooks may mount the
competition at `/kaggle/input/competitions/rsna-knee-abnormality-detection`. The notebook also
reads `train.csv` from there, for the constant predictor's Labelled prevalence.

### 5. Paste back

To the Container Agent: the printed output of cells 1–4 (bundle marker; wheel install line and
"decoders OK; N CPUs, R GB RAM"; profile and Series count; the timing line), the
`prediction-studies.csv` contents, the version's total run time from the version page, and the
Kaggle Runtime version shown under Environment.

## Results (Kaggle)

Mount layout, `!ls /kaggle/input /kaggle/input/*` in the new notebook (2026-10-02): `competitions/`
and `datasets/`; the competition at `/kaggle/input/competitions/rsna-knee-abnormality-detection`,
our datasets under `/kaggle/input/datasets/<owner>/`. The `kaggle` profile in `configs/paths.yaml`
pointed at the old layout and was corrected; the markers are found at either depth.

Run by the developer 2026-10-02, interactive (13:46) and as a saved version (13:54), notebook
`rsna-knee-submission`, GPU T4 x2, internet off, pinned environment; code dataset at commit
`8965c7e`. **Not submitted.**

| | Kaggle (saved version) | Kaggle (interactive) | Training Container (local) |
|---|---|---|---|
| Kaggle Runtime | `gcr.io/kaggle-gpu-images/python@sha256:37c64f7d…` (tag v170), the digest in `env/docker/kaggle-runtime.txt` | same | built to match (ADR-0006) |
| Wheels installed offline | yes, 2.1.0 / 2.4.0 / 2.6.0, decoders OK | yes | already installed |
| CPUs / RAM | **4 / 33.7 GB** | 4 / 33.7 GB | 64 / 304 GB |
| Studies / Series / Slices | 3 / 15 / 557, 0 fallback | same | same |
| Decode ms per Slice per worker | 22.7 | 21.8 | 41.4 |
| Transform, worker seconds | 3.9 | 3.8 | |
| Wall time, prediction | 9.1 s | 8.8 s | 11.9 s |
| Notebook total (version run) | ~32 s (log end; prediction ends at 22.8 s) | | |

## Conclusion

1. **The Kaggle side works offline**: the bundle datasets are found by marker under the new
   `/kaggle/input/datasets/<owner>/` layout, the wheels install without internet, the competition
   data is read from `/kaggle/input/competitions/...`, and a valid `submission.csv` is written.
   The scoring image is the one the Training Container mirrors.
2. **Decode budget, first estimate**: 9.1 s wall for 557 Slices is ~16 ms of wall time per Slice
   on 4 CPUs. The hidden test set (~1 300 Studies, ~242 k Slices, `docs/research/models.md` §7)
   would take ~65 min to decode and transform at that rate, leaving most of the 9 h for models.
   Caveats: 557 Slices is tiny, the placeholder files may have been in the page cache, and reading
   ~168 GB from Kaggle's input disk is unmeasured; the real figure can be higher.
3. **Only 4 CPUs and 34 GB RAM**: ticket 14 must overlap decoding with the GPU and keep the
   per-worker memory small; the decode path is the CPU bottleneck, not the model.
4. Cosmetic: every log line is printed twice (two handlers on the root logger in the notebook);
   fix when the notebook is next touched.
