# Research: the Preprocessing Pass (milestone 4)

Date: 2026-09-25. Scope: how to turn each Series of Raw Data into a uint8 `(S, 256, 256)` array in the Cache: intensity normalisation, non-square Slices, Slice order, odd Slices and Series, resolution and Slice count, and decode throughput in the Prep Env. Sources: the DICOM standard (PS3.3), library source code and docs (pydicom, pylibjpeg, OpenCV, CPython, nibabel, dcm2niix), the MRNet paper, and public code from RSNA 2024 Lumbar Spine winners and from participants in this competition. Anything without a primary source is marked **UNVERIFIED**. My own conclusions are marked **[opinion]**. Nothing was run against the Raw Data or the Raw Data sample (`cache/` is read-denied to this agent).

**Source caveat.** Kaggle's API did not work without credentials: `kernels/list?competition=rsna-knee-abnormality-detection` returned `401 Unauthenticated`, and `kernels/pull` returned `403 Permission 'kernels.get' was denied`. Kaggle writeup pages render client-side, so WebFetch got only their titles. Evidence for **this** competition therefore comes from participants' public GitHub repos. Those are their own code and experiment logs, but they are not top-ranked write-ups; they are cited as "participant" evidence. For RSNA 2024 this document uses the 2nd-place team's public code. The 1st-place write-up ([Kaggle](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/avengers-1st-place-solution)) could not be read: **UNVERIFIED**.

## Summary

- **Q2, intensity**: winners and participants clip to percentiles per Series: 1–99 (RSNA 2024 2nd place; participants here), or 2–98 for the most-copied public knee Cache. MR has no Rescale Slope/Intercept in its Image Module. Philips can still write them, and they can differ between Slices of one Series.
- **Q3, geometry**: RSNA 2024 2nd place stretches to 256 in stage 1 and uses aspect-preserving resize plus padding in stage 2. Participants here crop a fixed physical extent (130–160 mm) and then resize. OpenCV recommends `INTER_AREA` for shrinking.
- **Q4, order**: project `ImagePositionPatient` on the normal (row cosines × column cosines from `ImageOrientationPatient`). Filename order is known to scramble anatomy in this dataset. `InstanceNumber`, `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing` and `Laterality` are all read successfully by participants' code on Kaggle. The allow-list of 86 tags itself is not published anywhere I could reach.
- **Q7, odd Slices**: winners drop duplicate positions and resize any Slice whose shape differs. Participants skip unreadable Slices or blank them.
- **Resolution and Slice count**: a participant's controlled runs here found 336 → 448 px had no effect, 3 → 6 Slices per slot gave +0.024 macro AUC, and 12 Slices gave nothing more. MRNet kept every Slice at 256 × 256.
- **Throughput**: OpenCV releases the GIL. pylibjpeg's decoders do not. Uncompressed decoding is a `frombuffer`. The pass is bounded by `Z:` bandwidth: 570 GB at ~104 MB/s ≈ 1.5 h at best.

## Q2. Intensity normalisation to uint8

- DICOM PS3.3 C.8.3.1, the MR Image Module, has no Rescale Slope or Rescale Intercept attribute, and Photometric Interpretation for MR is `MONOCHROME1` or `MONOCHROME2` ([PS3.3 C.8.3](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.3.html)).
- Philips nonetheless writes `RescaleSlope`/`RescaleIntercept` plus a private scale slope `(2005,100E)`, and "in DICOM rescale values can in theory differ across 2D slices". dcm2niix then "will apply the requested rescale to each slice" ([dcm2niix Philips README](https://github.com/rordenlab/dcm2niix/blob/master/Philips/README.md)).
  → If rescale differs between Slices of one Series, raw stored values are on different scales. Percentiles over the whole Series would then mix those scales. So apply `value × slope + intercept` per Slice before computing the Series percentiles; it costs nothing when slope = 1 and intercept = 0 **[opinion]**. `decode_slice` deliberately returns stored values: `pydicom.pixels.pixel_array` does not apply the modality LUT ([pydicom docs](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.pixels.pixel_array.html)). Invert `MONOCHROME1`, as the RSNA 2024 2nd-place code does (`img = 1 - img`, [dcm_to_png.py](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py)).
- What others did:
  - RSNA 2024 2nd place (Artley): percentiles `(1, 99)` over the flattened pixels of **all Slices of the stack** on raw values, then clip, scale and `uint8`. In stage 1 the percentiles are taken before the resize and applied after it ([rsna.py `load_dicom_stack`, `percentile_norm`](https://github.com/brendanartley/RSNA-2024-Competition/blob/main/src/preprocess/rsna.py)).
  - RSNA 2024 2nd place (Ariyasu, same team): per-Slice min–max ([dcm_to_png.py](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py)).
  - MRNet: a "histogram-based intensity standardization algorithm", where "for each series, a representative intensity distribution was learned from the training set", then clipped to 0–255 ([Bien et al. 2018](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699)).
  - Participants here: per Series 1–99 over the whole volume "so slices keep their relative contrast" ([TranBaDat2607 sampling.py](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/src/rsna_knee/dicom/sampling.py)). Per Slice 1–99 ([pesanhane preprocessing.py](https://github.com/pesanhane/rsna-knee-abnormality-detection/blob/HEAD/src/preprocessing.py)). Per 3-Slice group 1–99 ([JunhaoLiXD README](https://github.com/JunhaoLiXD/RSNA_Knee_Abnormality_Detection)). One participant reverse-engineered the widely shared public knee Cache as "per-series 2–98th pct, 140 mm, area resize" ([TranBaDat2607 report.md, E5c](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/docs/report.md)). That is their reconstruction, not the author's statement: **UNVERIFIED**.
- z-score: no winner stores z-scores. They cannot be stored as uint8 without choosing a clip range anyway **[opinion]**.
- Before or after resize: clip-and-scale is an affine map followed by a clip. A linear or area resize commutes exactly with the affine part, and differs from it only at pixels near the clip limits **[opinion, arithmetic]**. The winners' order (percentiles from the full-resolution Series, resize in float, quantise once) avoids rounding to uint8 twice.
- **Recommendation**:
  1. Per Slice: stored values → float32 → apply rescale if present → invert if `MONOCHROME1`.
  2. Per Series: take the 1st and 99th percentiles of all Slices together at full resolution; record both values in the Cache index.
  3. Resize in float32, then clip, scale to 0–255, round, and cast to uint8 once.
  4. Encode `p1-99` in the Cache version, as `.claude/rules/preprocess.md` already requires.
  5. Do z-scoring or ImageNet normalisation in the training transform, never in the Cache.

## Q3. Non-square Slices and physical scale

- RSNA 2024 2nd place:
  - Stage 1 uses `PIL_resize(..., preserve_aspect=False)` to 256 × 256 with `Image.LANCZOS`. That is a stretch.
  - Stage 2 uses `A.LongestMaxSize(max_size=256, interpolation=cv2.INTER_LANCZOS4)` plus `A.PadIfNeeded(..., value=0)`. That is aspect-preserving with zero padding, after a crop around a predicted keypoint.

  ([rsna.py](https://github.com/brendanartley/RSNA-2024-Competition/blob/main/src/preprocess/rsna.py))
- MRNet: "scaled to 256 × 256 pixels"; the paper does not say how aspect ratio was handled ([Bien et al. 2018](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699)).
- Participants here:
  - A centre crop of fixed physical extent (`crop_mm`, 160 mm → 224 px), then bilinear resize. The justification: "PixelSpacing varies ~3.4x across the corpus" ([TranBaDat2607 sampling.py](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/src/rsna_knee/dicom/sampling.py)).
  - A 130 mm crop at 336 px = 0.387 mm/px ([Sibusiso-K 12-handover.md](https://github.com/Sibusiso-K/RSNA-Knee-Abnormality-Detection/blob/HEAD/docs/12-handover.md)).
  - A plain stretch to 288 with `cv2.INTER_AREA` ([pesanhane](https://github.com/pesanhane/rsna-knee-abnormality-detection/blob/HEAD/src/preprocessing.py)).

  None of them published an ablation of crop against no crop.
- OpenCV: `INTER_AREA` "may be a preferred method for image decimation, as it gives moire'-free results. But when the image is zoomed, it is similar to the INTER_NEAREST method"; "To shrink an image, it will generally look best with #INTER_AREA interpolation, whereas to enlarge an image ... #INTER_CUBIC (slow) or #INTER_LINEAR" ([imgproc.hpp](https://github.com/opencv/opencv/blob/4.x/modules/imgproc/include/opencv2/imgproc.hpp)).
- `PixelSpacing` is "adjacent row spacing (delimiter) adjacent column spacing", so it is (row = vertical, column = horizontal) ([PS3.3 C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html); [nibabel](https://nipy.org/nibabel/dicom/dicom_orientation.html)). Non-square pixels (`PixelSpacing[0] ≠ [1]`) are a second source of aspect distortion besides `Rows ≠ Columns`.
- **Recommendation** **[opinion]**:
  1. Preserve aspect in millimetres and pad to square. Scale so that the longer physical side, `max(Rows·Δrow, Columns·Δcol)`, maps to 256, correcting for non-square pixels. Zero-pad centrally. Use `INTER_AREA`, since almost every Slice shrinks (the one inspected is 960 × 960; the median Slice is ~526 KB, so ~512 × 512 × 2 bytes).
  2. Do not crop to a fixed number of mm in the Cache. Cropping is irreversible, the knee is not always centred, and no ablation shows it helps. Instead, record per Series `Rows`, `Columns`, `PixelSpacing`, the resulting mm/px, and the pad offsets in the Cache index. A training-time crop to fixed mm then stays possible.
  3. If CV later shows that physical scale matters, write a second Cache version at fixed mm/px.

## Q4. Slice order within a Series

- Definitions ([PS3.3 C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)):
  - `ImagePositionPatient` is "the x, y, and z coordinates of the upper left hand corner (center of the first voxel transmitted) of the image, in mm".
  - `ImageOrientationPatient` is "the direction cosines of the first row and the first column".
  - `SliceLocation` is relative to "an unspecified implementation specific reference point".
- nibabel orders Slices by the inner product of the position with the normal **n**, the cross product of the row and column cosines. It calls `ImageOrientationPatient`/`ImagePositionPatient` more reliable than `SliceLocation` ([nibabel DICOM orientation](https://nipy.org/nibabel/dicom/dicom_orientation.html)). PS3.3 itself says nothing against ordering by `InstanceNumber`.
- What others did:
  - RSNA 2024 2nd place sorts sagittal Series by `ImagePositionPatient[0]` and axial ones by `InstanceNumber` ([rsna.py](https://github.com/brendanartley/RSNA-2024-Competition/blob/main/src/preprocess/rsna.py)).
  - Ariyasu sorts by position, then `InstanceNumber`, and runs `drop_duplicates('x_pos')` ([dcm_to_png.py](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py)).
  - Both index a single patient axis, which is valid only for axis-aligned acquisitions. The normal projection covers oblique ones too **[opinion]**.
  - Participants here use the normal projection, then `SliceLocation`, then `InstanceNumber` ([pesanhane dicom.py](https://github.com/pesanhane/rsna-knee-abnormality-detection/blob/HEAD/src/dicom.py)). Another uses the projection, then `InstanceNumber`, then filename ([JunhaoLiXD README](https://github.com/JunhaoLiXD/RSNA_Knee_Abnormality_Detection)).
  - One participant samples Slices in **filename order** (`sorted(os.scandir(...))`) ([TranBaDat2607 header.py](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/src/rsna_knee/dicom/header.py)). That is a bug worth not copying.
- A pitfall specific to this dataset: "alphabetical filename order scrambles anatomy (e.g. InstanceNumbers 5, 10, 3, 2, 9 for the first five files)" ([sh0ch PROJECT_LOG.md](https://github.com/sh0ch/RSNA-knee-abnormality-detection/blob/HEAD/docs/PROJECT_LOG.md)). Our `raw.slice_paths` sorts by SOPInstanceUID "for determinism only; it is not anatomical order", which is consistent with that.
- **Tag availability**:
  - `docs/competition/dataset-description.md` says only "stripped to an allowlisted set of 86 metadata tags". The list is not published there, and I found no copy of it online.
  - Indirect evidence from code run on Kaggle's copy of the data: `InstanceNumber` runs 1 → 22 on a sample Series, and `PixelSpacing ≈ 0.33 mm`, `SliceThickness ≈ 3.4 mm` ([sh0ch PROJECT_LOG.md](https://github.com/sh0ch/RSNA-knee-abnormality-detection/blob/HEAD/docs/PROJECT_LOG.md)).
  - Orientation was read from the "headers of 20,792 slot series" and found "100% standard" ([TranBaDat2607 report.md, E5a](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/docs/report.md)).
  - A laterality log reports "tag on 50.0% of studies, x-sign agrees with it on 91.4% of 2050 comparable studies". The x-sign is `ImagePositionPatient`'s ([EDA notebook output](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/eda/rsna-knee-data-structure-eda-baseline.ipynb)).
  - The same code reads `SeriesDescription`, `SequenceName`, `ScanOptions`, `ScanningSequence`, `RepetitionTime`, `EchoTime`, `Laterality`, `ImageLaterality`, `Rows`, `Columns`, `RescaleSlope`, `RescaleIntercept` with `getattr(..., None)`. Their presence rate is not reported.
  - → **UNVERIFIED on our copy.** First task of milestone 4: dump the tag names of the Raw Data sample Slices in the container and record the list of 86 in `docs/competition/`.
- Pitfalls, and whether each has been seen:
  - **Mixed orientations or localizers within a Series**: no source reports them in this dataset. The E5a result ("100% standard") suggests they are rare, but it was one Slice per Series.
  - **Duplicate positions**: Ariyasu drops them. Their cause (multiple echoes, repeated acquisitions) is **UNVERIFIED** here.
  - **Varying `Rows`/`Columns` within a Series**: both RSNA 2024 codebases handle it (`cv2.resize` to the neighbour's shape; a participant here zero-fills instead), so it occurs in RSNA data. Its frequency in this dataset is **UNVERIFIED**.
- **Recommendation**:
  1. Read the header once per Slice, which the pass needs anyway. Collect `InstanceNumber`, `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `Rows`, `Columns`, `RescaleSlope`/`Intercept`, `PhotometricInterpretation` and `Laterality` into a per-Slice table written next to the Cache.
  2. Sort by `dot(IPP, cross(IOP[:3], IOP[3:]))`, breaking ties by `InstanceNumber`. Fall back to `InstanceNumber` when either tag is missing, and record which key was used.
  3. Take the Series' reference normal and shape from the majority of its Slices. Flag, and exclude from the array, any Slice whose normal differs by more than ~1° (a localizer or mixed plane) or whose shape differs; resize a differing shape only if its orientation matches.
  4. Keep the first Slice of each duplicate position and count the duplicates.
  5. Log every exclusion with a reason, so the rate is measured, not assumed.

## Q7. Undecodable or odd Slices and Series

- RSNA 2024 2nd place: no try/except around decoding; a differently shaped Slice is resized to its neighbour's shape; duplicate positions are dropped ([dcm_to_png.py](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py)).
- Ariyasu's code cites a fix from RSNA 2023 for signed data with `BitsStored < BitsAllocated`. It sign-extends by bit-shift, then applies the modality LUT ([dcm_to_png.py `standardize_pixel_array`](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py), citing [RSNA 2023 discussion 427217](https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection/discussion/427217), not read). Whether pydicom 3's `pixel_array` already handles this case: **UNVERIFIED** **[opinion: likely, since pydicom applies `PixelRepresentation`; check with one synthetic file in the tests]**.
- Participants here: skip unreadable Slices with a warning ([pesanhane dicom.py](https://github.com/pesanhane/rsna-knee-abnormality-detection/blob/HEAD/src/dicom.py)); a broken Slice "becomes a blank one, not a crash", and a missing Series is masked out ([TranBaDat2607 sampling.py, cache.py](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/src/rsna_knee/dicom/cache.py)). A submission falls back to 0.5 for every Finding if `main()` raises ([EDA notebook](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/eda/rsna-knee-data-structure-eda-baseline.ipynb)).
- **Recommendation** (in line with `.claude/rules/preprocess.md`):
  - Log and skip an undecodable Slice; never insert a blank Slice, because a blank looks like anatomy to a 3D encoder **[opinion]**.
  - A Series with zero decodable Slices, or with a constant volume (p99 = p1), gets no array and a status in the index. Datasets then treat it like a Series absent from the Study.
  - Per Series, record: Slices listed, decoded, excluded (with reason), and the sort key used.
  - Use exactly the same code path in the Submission notebook, so the hidden test set cannot crash inference.

## Resolution (256 vs higher) and all Slices vs fixed count

- MRNet: 256 × 256, all Slices (17–61 per Series), max-pooled across Slices. Validation AUC was 0.965 for ACL and 0.847 for meniscal tear ([Bien et al. 2018](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699)). The meniscus AUC comes from the paper's abstract, **UNVERIFIED** against the fetched text.
- This competition, from one participant's controlled fold-0 runs (fold noise ±0.011): 448 px against 336 px was +0.0033 with a spatial head and −0.0014 with a pooled head, "null" either way; 12 Slices per slot against 6 was "null (saturated)". The one gain was "slice coverage 3 → 6, +0.0236 across all five folds, concentrated on the focal findings (Fracture +0.068, PF OA +0.049) while diffuse ones barely moved (Effusion +0.007)" ([Sibusiso-K 12-handover.md](https://github.com/Sibusiso-K/RSNA-Knee-Abnormality-Detection/blob/HEAD/docs/12-handover.md)). Caveat: that was DINOv2-small, mostly frozen, on a 130 mm crop, so the result may not carry over to fine-tuned CNNs.
- Another participant: "a frozen encoder plateaued regardless of resolution/coverage/aggregation changes" ([TranBaDat2607 EDA_BASELINE_RESULTS.md](https://github.com/TranBaDat2607/RSNA-Knee-Abnormality-Detection/blob/HEAD/EDA_BASELINE_RESULTS.md)).
- I found no primary knee-MRI paper with a resolution ablation for classification of these Findings (the search turned up segmentation studies only). fastMRI, SKM-TEA and OAI papers were not checked: **UNVERIFIED**.
- **Recommendation** **[opinion]**:
  - 256 for Cache v1. It fits the "Cache in RAM" plan (~54 GB); 384 would be ~121 GB. There is no evidence higher resolution pays here, and the version string lets a 384 pass be added later.
  - Keep **every** Slice in the Cache, in anatomical order, with no Slice-count resampling. Coverage is the one lever shown to matter, and choosing a fixed count or a central window (one participant uses the central 60%) is a training-time decision that should stay a config knob.

## Throughput: decode, threads vs processes on Windows over SMB

- The Raw Data is all Explicit VR LE (`docs/competition/README.md`), so decoding is parsing plus a `frombuffer`. Work per Slice is: SMB open and read (~526 KB median), header parse (pure Python), and float32 conversion. Per Series: percentiles, `cv2.resize`, `np.save`.
- GIL:
  - OpenCV's Python bindings wrap every call in `ERRWRAP2`, which constructs `PyAllowThreads` (`PyEval_SaveThread`). `cv2.resize` therefore runs without the GIL ([cv2_util.hpp](https://github.com/opencv/opencv/blob/4.x/modules/python/src2/cv2_util.hpp)).
  - pylibjpeg's JPEG 2000 and JPEG decoders call C `Decode(...)` with no `nogil` block, so they hold the GIL ([_openjpeg.pyx](https://github.com/pydicom/pylibjpeg-openjpeg/blob/main/openjpeg/_openjpeg.pyx), [_libjpeg.pyx](https://github.com/pydicom/pylibjpeg-libjpeg/blob/main/libjpeg/_libjpeg.pyx)). That matters only for the hidden test set, not for this pass.
  - Blocking file reads release the GIL (standard CPython I/O behaviour; no specific doc cited). Whether numpy's `percentile` releases it is **UNVERIFIED**.
- Windows processes: `spawn` is the default start method on Windows, so each worker re-imports the modules and receives its arguments by pickling ([CPython multiprocessing](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods)).
- RSNA 2024 2nd place used `mp.Pool(mp.cpu_count())` over Series ([rsna.py](https://github.com/brendanartley/RSNA-2024-Competition/blob/main/src/preprocess/rsna.py)) and `dicomsdl` for speed ([dcm_to_png.py](https://github.com/yujiariyasu/rsna_2024_lumbar_spine_degenerative_classification/blob/main/dcm_to_png.py)). A participant here decoded 23,089 Series (9 Slices each, a subset) in ~17 min with a thread pool on Kaggle (CPU count not stated; EDA notebook log above).
- Bound: `Z:` reads at 104 MB/s sequentially and is latency-bound (`docs/environment.md`). 570 GB / 104 MB/s ≈ 1.5 h is the floor; below it, only concurrency hides the per-file latency.
- No primary source gives pydicom slices/s: **UNVERIFIED**, measure it.
- **Recommendation** **[opinion]**:
  - A `ProcessPoolExecutor` over Series (spawn-safe: top-level worker function, arguments are plain strings), ~16 workers. Inside each worker, a small `ThreadPoolExecutor` (~4–8 threads) reads that Series' Slices, because I/O dominates and releases the GIL. Set `cv2.setNumThreads(1)` in each worker to avoid oversubscribing 64 hardware threads.
  - Pilot on ~50 Series with worker counts {8, 16, 32} × threads {1, 4, 8}. Pick the knee of the MB/s curve, stopping near 104 MB/s.
  - Make the pass resumable: skip a Series whose `.npy` and index row already exist, and write via a temporary file plus rename.

## Open questions

1. The list of 86 allow-listed tags, and the presence rate of `ImagePositionPatient`, `ImageOrientationPatient`, `InstanceNumber`, `PixelSpacing`, `RescaleSlope`, `PhotometricInterpretation` and `Laterality` on the Raw Data sample (container), then across all Series (the pass's per-Slice table).
2. How often a Series has mixed normals, differing shapes, duplicate positions, rescale that varies between Slices, or `MONOCHROME1`. The pass should log these rather than assume them.
3. Does pydicom 3's `pixel_array` handle signed data with `BitsStored < BitsAllocated` (the RSNA 2023 issue)? Test it with a synthetic file.
4. Measured Slices/s and MB/s from the pilot, against the ~1.5 h bandwidth floor.
