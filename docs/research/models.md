# Research: model choices (milestones 5 and 7)

Date: 2026-09-25. Scope: per-Series encoders, Slice- and Study-level aggregation, prior art, training on noisy Derived Labels, model libraries, the inference budget on the Kaggle Runtime, and a baseline recommendation for milestone 5. Primary sources only: papers (arXiv, PLOS Medicine, ICML), the winners' own Kaggle write-ups (read as raw Markdown through Kaggle's discussion API) and their GitHub READMEs, Hugging Face model cards, official GitHub repositories and licence files, PyPI metadata, NVIDIA and PyTorch docs. Anything without a primary source is marked **UNVERIFIED**, and my own conclusions are marked **[opinion]**. Nothing was trained, installed or downloaded. Every number that has to be measured on this machine or on Kaggle is listed under Open questions.

Facts about this project come from `docs/competition/README.md`, `docs/experiments/000-data-audit.md`, `docs/experiments/001-training-container.md`, `env/docker/requirements.txt` and `env/docker/kaggle-runtime.txt`, and they are cited by path.

## Summary

- **The closest prior art, RSNA 2024 Lumbar Spine, was won by 2D CNNs over Slices with a sequence or attention aggregator, not by 3D CNNs.** 1st place used ConvNeXt-S / EfficientNetV2-S, a bi-LSTM and attention-MIL over 5 Slices. They list as not working: "large models (convnext-large < convnext-base < convnext-small)", "vision transformers", Mamba and self-attention in place of the bi-LSTM, and "long epochs". 3rd place list "3D-CNN" and "2D-CNN + LSTM" under what did not work, and they used attention over 10–15 Slices from ResNet18 up to ConvNeXt-T at 160–320 px. ([1st](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/540091), [3rd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539453))
- **Label noise was worth ~1 % in the lumbar competition.** 2nd place dropped training samples whose out-of-fold ensemble prediction was ≥ 0.8 away from the label: "This magic improved our score by 1% on both public and private leaderboards." Brendan Artley's part of that team used confident-learning denoising and `0.5*loss_with_labels + 0.5*loss_with_pseudolabels`. ([2nd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539452), [Artley repo](https://github.com/brendanartley/RSNA-2024-Competition))
- **MRNet (Stanford knee MRI, 3 planes) set the template this task inherits.** An ImageNet AlexNet per Slice at 256×256, max-pooling across Slices, one model per plane, then logistic regression over the 3 planes' outputs. AUC 0.965 for ACL and 0.847 for meniscus on 120 internal exams. ([Bien et al. 2018](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699))
- **The RSNA-MICCAI 2021 brain tumour winner warns what happens with tiny or noisy labels.** Identical reruns gave CV "between 0.53 and 0.62". He scored ideas by 20–50 seeds × 5 folds, and his winner was a small 3D ResNet10 in MONAI. "Deep CNNs", "Ensembling" and "Pretrained on brain images" are on his list of what did not work. 2nd place was EfficientNet-B0 + LSTM over 10 uniformly subsampled Slices. ([1st](https://www.kaggle.com/c/rsna-miccai-brain-tumor-radiogenomic-classification/discussion/281347), [2nd](https://www.kaggle.com/c/rsna-miccai-brain-tumor-radiogenomic-classification/discussion/280033)) **[opinion]** Our 58 Labelled Studies have the same problem: they can confirm only large differences (§5).
- **Recent papers also favour 2D encoders.** AnyMC3D reports that "2D-based methods surpass 3D architectures for 3D classification". Its method is frozen 2D foundation models (DINOv2/v3 ViT-L, MedImageInsight, MedGemma) with attention pooling over Slice embeddings and ~1M trainable parameters per task. Its benchmark includes shoulder MRI but no knee. ([arXiv 2512.12887](https://arxiv.org/html/2512.12887))
- **Licences of weights**: timm's ConvNeXt, EfficientNet(V2) and MaxViT weights are Apache-2.0, RegNetY `tv2` is BSD-3, DINOv2 is Apache-2.0, MedicalNet and RadImageNet repos are MIT. DINOv3 is under its own "DINOv3 License" behind a gated form. BiomedCLIP is MIT but "research only". OrthoFoundation, a DINO-based knee X-ray and MRI foundation model, is CC BY-NC-ND and its weights are not confirmed released. The rules allow external models and exempt "pretrained models with an incompatible license" from the winner's CC-BY-NC grant, but open-source code must be OSI-licensed (`docs/competition/rules.md` §5, §6 and the General Rules "Use of Open Source" clause).
- **Libraries**: `timm==1.0.26` is already in both our image and the Kaggle Runtime. MONAI 1.6.0 is a pure-Python wheel (`py3-none-any`, `torch>=2.8`) and it is **not** in the Kaggle Runtime. Its C++/CUDA extensions build only with `BUILD_MONAI=1`. **`mamba-ssm`, `causal-conv1d` and `flash-attn` ship sdists only (compiled CUDA)**, and FlashAttention-2 does not support Turing (T4). ([PyPI](https://pypi.org/project/monai/), [MONAI install](https://github.com/Project-MONAI/MONAI/blob/dev/docs/source/installation.md), [flash-attention](https://github.com/Dao-AILab/flash-attention))
- **Inference budget [opinion]**: the hidden test is about 7 200 Series, 242 k Slices and 168 GB of DICOM. One ConvNeXt-S pass at 256² is ~5.5 PFLOP, or ~3 min on 2× T4 at 25 % of peak. The 9 h limit does not constrain a single model or a 5-fold ensemble. Reading and decoding 168 GB of DICOM on Kaggle's CPUs is the likely bottleneck and must be measured (§7).
- **Recommendation [opinion]**: for milestone 5, one shared 2.5D ConvNeXt-T (ImageNet-22k) encoder at 256² over 24 resampled Slices per Series. A bi-GRU and attention pool within each Series, plus a Series Descriptor embedding. 12 Finding queries attend over the Series tokens and each gives one logit. BCE on soft Derived Labels. CV on the Report-only Studies, with the 58 Labelled Studies as a held-out check. Milestone 7, ranked: (1) OOF-based label denoising and self-distillation; (2) a second backbone and 384² for an ensemble; (3) frozen DINOv2 features as a cheap, diverse extra member.

## 1. What shapes the choice

From the repo docs:

- **Unit of prediction**: Study, 12 independent sigmoids, macro ROC AUC (`docs/competition/README.md`). AUC is rank-based, so calibration and `pos_weight` matter less than ranking quality **[opinion]**.
- **Input**: 3–14 Series per Study (median 5, mean 24 371 / 4 407 = 5.53). Plane × contrast counts: Sag 5 197 / 4 667, Cor 3 985 / 4 624, Ax 1 179 / 4 719 for Fluid_Sensitive 0 / 1. `Fat_Suppression` duplicates `Fluid_Sensitive`. So the Series Descriptor has 6 values (`docs/experiments/000-data-audit.md`).
- **Slices per Series**: median 30, p95 45, max 320. Axial has a long tail (p95 144). The Cache keeps every Slice and the sampler subsamples (`docs/PLAN.md` milestone 4).
- **Labels**: 58 Labelled Studies, 4 349 Report-only. Derived Labels are the main signal (`docs/PLAN.md`).
- **Training hardware**: 4× A5000 24 GB, torch 2.10.0+cu128. Multi-GPU needs `NCCL_CUMEM_ENABLE=0`, and NCCL bus bandwidth is only ~4 GB/s over SHM (`docs/experiments/001-training-container.md`). **[opinion]** DDP gradient all-reduce of a 30–50M-parameter model (~60–100 MB in bf16) costs ~25 ms per step at 4 GB/s. That is fine. Model parallelism or large ViTs would hurt more.
- **Inference hardware**: the recorded Kaggle GPU notebook has **2× Tesla T4** (`env/docker/kaggle-runtime.txt`). A T4 has 16 GB, 65 TFLOPS mixed-precision FP16, 8.1 TFLOPS FP32 and 320+ GB/s ([NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)). NVIDIA's page gives no BF16 figure. **[opinion]** Train with bf16 autocast if convenient, but validate fp16 inference (overflow) before relying on it on the T4. Kaggle notebook CPU count and RAM: **UNVERIFIED** (Kaggle's docs page did not render).
- **Efficiency track**: a separate prize ranks by private metric and evaluation wall time (`docs/competition/overview.md`), so every minute of decoding counts there.

## 2. Prior art

### 2.1 RSNA 2024 Lumbar Spine Degenerative Classification (Kaggle)

Multi-Series MRI (Sag T1, Sag T2/STIR, Ax T2), one Study, 25 targets × 3 severities. Unlike us, the organisers gave **coordinates** of each finding, so every top team used a two-stage "localise, then classify crops" pipeline. We have no coordinates, so the transferable parts are the stage-2 classifiers and the training tricks. Winners are listed on [RSNA's page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/lumbar-spine-degenerative-classification-ai-challenge).

| Place | Stage-2 encoder, input | Slice handling / aggregation | Tricks | Did not work |
|---|---|---|---|---|
| [1st](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/540091) (solo, trained on Colab T4) | ConvNeXt-S, EfficientNetV2-S; 5 Slices cropped from 512² | Per-Slice encoder → 2-layer bi-LSTM → attention-MIL (Ilse-style `tanh → Linear` scores, softmax), with an auxiliary attention loss. "MIL was better than simple 2.5D". Attention-MIL took public LB 0.37 → 0.35; bi-LSTM, aux losses and the ensemble took it to 0.33. | Random shift of the chosen Slice index (±2) was "crucial"; RandomBrightnessContrast, ShiftScaleRotate. 7 epochs (ConvNeXt), 14 (EffNetV2). Stage 1 used a hand-written 3D ConvNeXt for Slice-index prediction. | Mamba or self-attention instead of bi-LSTM; long epochs; large models; ViTs. |
| [2nd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539452) (4-person team) | ConvNeXt-S (Ariyasu); Artley: encoder → LSTM → attention over 24 (T1) or 5–16 (T2) Slices ([repo](https://github.com/brendanartley/RSNA-2024-Competition)) | MIL over 5 Slices; T1/T2 sometimes as separate channels | Removed samples whose ensemble OOF was ≥ 0.8 from the label: +1 % public and private. Artley: confident-learning denoising, 50/50 loss on labels and pseudo-labels, manifold mixup on embeddings, reversed Slice order, 9-rotation TTA. | Artley: an axial T2 pipeline added only 0.01–0.02 CV and did not help the team blend. |
| [3rd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539453) | ResNet18 (160–224), EffNet-B4, EffNetV2-S/RW, ConvNeXt-N/T (224–320), MaxViT-N (256) | 15 equally spaced Sag Slices and 10 Ax Slices → per-Slice features → attention; Sag T1 + Sag T2 + Ax T2 combined in one model | 10–20 epochs, AdamW lr 2.5e-5, OneCycle, batch 2–8, drop_path 0.2–0.3, CoarseDropout, optional Mixup. Pooled all levels/sides as samples (5–10× data). Averaged 30 models. Soft pseudo-labels "not significant", kept for diversity. | One-stage solution, "3D-CNN", "2.5D-CNN + Attention", "2D-CNN + LSTM", focal loss, long epochs, per-level specialist models. |
| [4th](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539443) | caformer_s18, resnetrs50, rdnet_tiny, maxxvitv2_nano | Per-Slice 2D backbone → transformer encoder + attention pooling. "A key technique … apply attention pooling to the features before inputting them into the transformer and calculate the auxiliary loss." Sagittal volumes padded or interpolated to 20–30 Slices. | Stacking with MLP/LightGBM/XGBoost | — |
| [5th](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539472) | ConvNeXt-S/T, caformer_s18, pvt_v2_b3 (stage 2); "convnext demonstrated the best performance" over RegNet and EfficientNet | CNN + RNN over (5, 128, 128) crops, then an RNN across the classes of one level | **CutMix p=1.0** was the strongest regulariser. Two-step training: full model with plain loss for AUC, then a head-only fine-tune for the weighted metric. | Bigger CNN backbone for stage 2, label smoothing, stage-1 mask as an extra channel. |

**[opinion] Takeaways for us**: small-to-mid 2D CNNs (ConvNeXt-T/S, EfficientNetV2-S) + a Slice aggregator with attention pooling are the consensus. Sequence models (LSTM/GRU) helped 1st, 2nd and 5th place but not 3rd, so it is a cheap ablation, not a certainty. 3D CNNs and ViTs lost when people compared them. Short training (7–20 epochs) and noise handling paid off. We cannot copy the localisation stage. Knee Findings are spread across the joint (Effusion, Synovitis and Baker's cyst are not one small point), so whole-Slice input at 256–384 is a reasonable start.

### 2.2 MRNet (Bien et al., PLOS Medicine 2018)

([paper](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699))

- Data: 1 370 Stanford knee exams (1 130 train / 120 tune / 120 validation). External set: 917 exams from Croatia.
- Input: Sag T2, Cor T1 and Ax PD, each Slice scaled to 256×256, with histogram-based intensity standardisation.
- Model: an ImageNet AlexNet per Slice, global average pool, **max-pool across Slices**, then FC + sigmoid. There is one MRNet per plane and task, and logistic regression combines the 3 planes.
- Augmentation: rotation ±25°, shift ±25 px, horizontal flip p=0.5. Class-weighted BCE, 50 epochs, ~6 h per model on a GTX 1070.
- AUC: abnormality 0.937, ACL 0.965, meniscus 0.847. External ACL 0.824 without retraining, 0.911 after retraining.
- **[opinion]** This is the minimum viable baseline. Max-pooling over Slices is a sensible prior for focal Findings (tears, fracture, contusion). Per-plane models + late fusion are the simplest multi-Series design and a good ablation against a joint Study model. MRNet's data is on the Stanford AIMI site ([page](https://stanfordmlgroup.github.io/competitions/mrnet/)). Its access terms, and whether it counts as "publicly available and equally accessible" external data here: **UNVERIFIED**. There are unread forum threads on exactly this (§2.5).

### 2.3 RSNA-MICCAI Brain Tumor Radiogenomic Classification 2021 (Kaggle)

Winners listed on [RSNA's page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/brain-tumor-ai-challenge-2021).

- [1st place](https://www.kaggle.com/c/rsna-miccai-brain-tumor-radiogenomic-classification/discussion/281347): "Training the same model with the same everything … will give different aucroc scores". An EfficientNet-B0 trained 100 times gave CV 0.53–0.62. He ranked ideas by averaging 20–50 runs × 5 folds. The final model was a MONAI 3D ResNet10 at 256², BCE, Adam, 15 epochs, batch 4–8. Choosing the central Slice by largest brain area gave +0.01–0.02 CV. Did not work: "2d CNNs", "Deep CNNs", "Ensembling", "Pretrained on brain images", "Using the metadata from the DCIM images".
- [2nd place](https://www.kaggle.com/c/rsna-miccai-brain-tumor-radiogenomic-classification/discussion/280033): EfficientNet-B0 on 4-channel (one per sequence) images at 256², T=10 uniformly subsampled Slices, 2-layer LSTM (hidden 32), BCE, 15 epochs, 5-fold mean. "Using too many and/or heavy augmentation methods did not help".
- **[opinion] Lesson**: that competition's target was barely learnable from the images, so it is an extreme case. The transferable point is about measurement. With a small or noisy evaluation set, seed variance can be as large as the effect you are testing. We need (a) a CV set large enough to rank ideas, which means the Derived-Label CV over ~4 349 Studies, and (b) several seeds before believing a small gain. The 58 Labelled Studies alone cannot do this (§5).

### 2.4 2D foundation models for 3D medical classification

- **AnyMC3D** ([arXiv 2512.12887](https://arxiv.org/html/2512.12887)): frozen 2D foundation models (MedImageInsight DaViT 365M, MedGemma SigLIP 432M, DINOv2/DINOv3 ViT-L 300M) with light adapters. "Slice embeddings are stacked … and aggregated using a learnable task query", with ~1M parameters per task. Its 12 tasks include shoulder MRI (biceps tear, bursal fluid, labrum tear) but no knee. Claims "2D-based methods surpass 3D architectures". Code release: **UNVERIFIED** (not found in the paper page).
- **Raptor** ([arXiv 2507.08254](https://arxiv.org/abs/2507.08254), ICML 2025): train-free volume embeddings. A frozen natural-image 2D foundation model encodes Slices along three axes, and random projections compress the tokens. Reports gains over medical-volume-pretrained models (SuPreM, Merlin, VoCo, SLIViT). Which DINO size, embedding size and code URL: **UNVERIFIED** (abstract only).
- **[opinion]** These papers support a frozen DINOv2 feature extractor + attention aggregator as a cheap, diverse ensemble member. They do not show that it beats a fine-tuned ConvNeXt on a 4 k-Study supervised task. ViT-L at 518² is also expensive on a T4 (§7).

### 2.5 This competition's own forum: not read

This competition's forum (127 topics on 2026-09-25) has threads directly on this note's questions. By title only: "Best single-model score", "Scaling the encoder bought us nothing (+0.0011)", "Plateau at 0.903: sharing my pipeline and ablations", "From AlexNet to DINOv3: A Practical Backbone History…", "Dinov2 Base vs Small at 224 resolution", "RSNA Raptor Weights", "Has anyone tried a GRU/LSTM head over slices here?", "Why everyone's Synovitis AUC is stuck around 0.6-0.7", "9h runtime question", "[PSA] 3 code-submission gotchas: GPU incompatibility, missing DICOM codecs, input path quirks", "Metric edge cases: single-class label columns, and corrupted DICOMs in the test set", "Six data traps in RSNA Knee: slice order, missing laterality, silent reports", and several licence and external-data threads ("Are CC-BY-NC pretrained weights compatible with the winners open-licence obligation?", "Rule 2.6(a) and registration-gated public datasets (MRNet, OAI, etc.)"). **The content of these threads was not read.** My tool permissions blocked reading third-party forum text in this session, so nothing in this note depends on them. See Open questions.

## 3. Per-Series encoders

### 3.1 Options

- **2.5D (2D encoder per Slice, neighbouring Slices as the 3 input channels) + Slice aggregator.** This is what the lumbar winners and MRNet used. It uses ImageNet weights directly (3 channels = Slices i−1, i, i+1), it handles any Slice count, it batches well, and it runs fast on a T4. **[opinion]** Default choice.
- **Native 3D CNNs** (3D ResNet / MedicalNet, MONAI DenseNet121/ResNet, X3D, torchvision `r3d_18`). These need a fixed depth (resample to D=32), and anisotropy is a problem: in-plane ~0.3–0.5 mm vs 3–4 mm Slice spacing is typical for knee MRI (**UNVERIFIED** for this data; the Cache stores no spacing). Pretraining is weak: MedicalNet was trained on segmentation of 23 datasets and Kinetics is video. Lumbar 3rd place found 3D-CNN did not work. The brain tumour winner used 3D ResNet10, but on a near-unlearnable task. **[opinion]** Not for the baseline. Maybe a diversity member late in milestone 7.
- **Video models** (R(2+1)D, X3D, VideoMAE). These treat Slices as frames. Kinetics priors are about motion, which is irrelevant here. **[opinion]** Skip.
- **Frozen foundation model + trained aggregator** (DINOv2/v3, AnyMC3D-style). Cheap to train once embeddings are cached. Expensive to extract at high resolution. **[opinion]** A milestone-7 candidate.

### 3.2 Candidate 2D encoders (timm; all already in `timm==1.0.26`, present in both environments)

Params and GMACs are at the model card's native size. For 256² input, scale GMACs by (256/native)².

| Model (timm tag) | Params | GMACs @ native | Native px | Weights licence | Notes |
|---|---|---|---|---|---|
| `convnext_tiny.fb_in22k_ft_in1k` | 28.6 M | 4.5 @ 224 | 224 (test 288) | Apache-2.0 ([card](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k)) | Lumbar 3rd and 5th place. **[opinion]** Baseline. |
| `convnext_small.fb_in22k_ft_in1k` | 50.2 M | 8.7 @ 224 | 224 (test 288) | Apache-2.0 ([card](https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k)) | Lumbar 1st/2nd/5th stage 2. |
| `tf_efficientnetv2_s.in21k_ft_in1k` | 21.5 M | 5.4 @ 300 | 300 (test 384) | Apache-2.0 ([card](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k)) | Lumbar 1st/3rd. BatchNorm: needs a sensible batch of Slices. |
| `efficientnet_b0.ra_in1k` | 5.3 M | 0.4 @ 224 | 224 | Apache-2.0 ([card](https://huggingface.co/timm/efficientnet_b0.ra_in1k)) | Brain-tumour 2nd. An efficiency-track candidate. |
| `regnety_016.tv2_in1k` | 11.2 M | 1.6 @ 224 | 224 | BSD-3-Clause ([card](https://huggingface.co/timm/regnety_016.tv2_in1k)) | Lumbar 5th tried RegNet; lost to ConvNeXt. |
| `maxvit_tiny_tf_512.in1k` | 31.0 M | 33.5 @ 512 | **fixed 512** | Apache-2.0 ([card](https://huggingface.co/timm/maxvit_tiny_tf_512.in1k)) | MaxViT's window partition needs sizes divisible by its window; lumbar 3rd used MaxViT-N at 256. Costly. |
| `vit_small_patch14_dinov2.lvd142m` | 22.1 M | 46.8 @ 518 | 518 (patch 14) | Apache-2.0 ([card](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)) | Frozen-feature option; ~5.4 GMACs at 224 (46.8 × (224/518)²) **[opinion]**. |
| DINOv3 ViT-S/B/16, ConvNeXt-T/S/B/L | ConvNeXt-T 29 M … L 198 M | — | patch 16 | "DINOv3 License", gated form ([repo](https://github.com/facebookresearch/dinov3), [licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)) | timm ≥ 1.0.20 supports it. The licence permits commercial use and redistribution with the licence attached, plus trade-control terms. **Not OSI** (see §3.4). |

### 3.3 Medical- and knee-pretrained weights

| Weights | What | Licence / access | Fit |
|---|---|---|---|
| RadImageNet ([repo](https://github.com/BMEII-AI/RadImageNet)) | ResNet50, DenseNet121, InceptionResNetV2, InceptionV3 pretrained on radiology (CT/MRI/US) | Repo MIT. PyTorch weights on Google Drive (direct link). Dataset by request. | Only older CNNs, none of the backbones that won the lumbar competition. **[opinion]** Low priority; the evidence that it beats ImageNet-22k ConvNeXt is not established. |
| MedicalNet ([repo](https://github.com/Tencent/MedicalNet)) | 3D ResNet-10…200 from 23 segmentation datasets (2019) | MIT; Google Drive / Weiyun | Only if we try 3D. Brain-tumour 1st place found brain pretraining did not help. |
| SAM-Med3D ([repo](https://github.com/uni-medical/SAM-Med3D)) | Promptable 3D segmentation | Apache-2.0 | Segmentation encoder, not classification. **[opinion]** Skip. |
| BiomedCLIP ([card](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)) | ViT-B/16 224, PMC-15M figure–caption pairs | MIT, but "Any deployed use case … is currently out of scope" | Figures, not MRI volumes. **[opinion]** Skip. |
| MedSAM | Promptable 2D segmentation | Licence **UNVERIFIED** (not fetched) | Segmentation. Skip. |
| OrthoFoundation ([arXiv 2601.18250](https://arxiv.org/abs/2601.18250)) | DINO-backbone foundation model on 1.2 M knee X-ray + MRI images; "ranked first in MRI structural injury detection" | Paper CC BY-NC-ND 4.0. Weight release **UNVERIFIED**. | Would be the most on-target prior if the weights are public. Check. |
| Pillar-0 ([arXiv 2511.17803](https://arxiv.org/abs/2511.17803), [HF collection](https://huggingface.co/collections/YalaLab/pillar-0)) | 3D radiology foundation model (abdomen/chest/head CT, **breast** MRI) | ECL-2.0 per search listing (**UNVERIFIED**, card not opened) | No knee/MSK MRI in pretraining. **[opinion]** Skip. |
| MRNet weights | — | The official site lists no released weights (**UNVERIFIED**) | — |

### 3.4 Rules on external models

From `docs/competition/rules.md`:

- §6: external data and models are allowed if "publicly available and equally accessible … at no cost", or if they meet the "Reasonableness" standard.
- §5: "In the event that input data or pretrained models with an incompatible license are used … you do not need to grant an open source license … for that data and/or model(s)".
- General Rules, "Use of Open Source": open-source **code** in the submission must be under an OSI-approved licence that does not limit commercial use.

**[opinion]** timm (Apache-2.0) and MONAI (Apache-2.0) code is fine, and Apache/BSD/MIT weights are clean. DINOv3 weights are usable under §5, but the DINOv3 *code* licence is not OSI. Load DINOv3 through timm (Apache code) rather than the `dinov3` repo code, and check the host's forum rulings first. For any weights, what goes into the Kaggle dataset is **our fine-tuned `state_dict`**. The Submission builds the architecture with `pretrained=False`, so no hub download happens offline.

## 4. Aggregation

### 4.1 Within a Series (Slices → Series token)

| Option | Evidence | Note |
|---|---|---|
| Max-pool | MRNet | No parameters; good prior for focal Findings. |
| Mean-pool | — | Weak for focal findings **[opinion]**. |
| Attention-MIL ([Ilse et al., ICML 2018](https://arxiv.org/abs/1802.04712)) | Lumbar 1st (with bi-LSTM), 3rd, 4th | Permutation-invariant. Attention weights give Slice-level interpretability. |
| bi-LSTM/GRU → attention | Lumbar 1st (+0.02 LB), 2nd (Artley), 5th; brain-tumour 2nd | Uses Slice order, which carries anatomy (medial→lateral in Sag). Lumbar 3rd found "2D-CNN + LSTM" did not work for them. |
| 1D transformer → attention | Lumbar 4th (attention pool + aux loss before the transformer); 1st found self-attention < bi-LSTM | More data-hungry **[opinion]**. |

**Slice sampling [opinion]**: resample each Series to a fixed K Slices by linear index over its full extent. Uniform subsampling, as in brain-tumour 2nd and lumbar 3rd, keeps the whole anatomy. A crop around the centre would drop the medial or lateral compartment on Sag/Cor. Use K=24 for the baseline, and jitter the indices during training (lumbar 1st: index shift "crucial"). Axial Series longer than p95 (144) are downsampled by the same rule. The 2.5D channel stack uses the resampled neighbours.

### 4.2 Across Series (Series tokens → Study)

Each Series token gets a learned embedding for its Series Descriptor (Anatomical_Plane × Fluid_Sensitive, 6 values) added before aggregation. Options:

1. **Per-plane late fusion (MRNet)**: one model per plane, then logistic regression. Simple, but it wastes shared features and needs a policy for missing or duplicate planes.
2. **Attention-MIL over Series**: one attention pool for all 12 Findings.
3. **Per-Finding query attention**: 12 learnable queries cross-attend over the Series tokens, with one logit per query. This is AnyMC3D's "learnable task query" applied per Finding. It lets, say, ACL attend to Sag fluid-sensitive Series and Medial OA to Cor, and it handles 3–14 Series with a key padding mask. **[opinion]** Best cost/benefit.
4. **Small transformer (1–2 layers) over Series tokens + 12 queries**: lets Series exchange information first. **[opinion]** Ablation after 3.

**[opinion] Training shape**: one sample = one Study, cap 8 Series (94 % of Studies have ≤ 8: 4 128 / 4 407 from the audit histogram). When there are more than 8, keep one Series per Series Descriptor first, then fill at random. Everything runs end-to-end through the shared encoder with timm `set_grad_checkpointing()`: 5 Series × 24 Slices = 120 images at 256² per Study. A faster-iterating alternative is two stages: (a) train a Series-level model on Study labels (noisy MIL, MRNet-style); (b) cache its Series embeddings once; (c) train the Study aggregator on the cached embeddings in minutes. That makes Derived-Label variants (§5) cheap to compare.

## 5. Learning from noisy Derived Labels + 58 Labelled (brief; a separate Derived Labels note will follow)

- **Uncertain and "not mentioned" are real categories.** CheXpert labelled Reports with an uncertainty class and compared U-Ignore, U-Zeros, U-Ones, U-SelfTrained and U-MultiClass, finding that "different uncertainty approaches are useful for different pathologies" ([Irvin et al. 2019](https://arxiv.org/abs/1901.07031)). **[opinion]** Emit three states per Finding from the Report (positive / negative / uncertain-or-absent). Train with soft targets (e.g. 0.95 / 0.05 / a per-Finding prior) or mask the uncertain state, and choose per Finding.
- **Noise-robust loss**: Generalized Cross Entropy interpolates between CE and MAE ([Zhang & Sabuncu, NeurIPS 2018](https://arxiv.org/abs/1805.07836)). Lumbar 5th place found label smoothing did not work (§2.1). **[opinion]** Start with BCE on soft targets. Try GCE only if the OOF analysis shows systematic noise.
- **Denoising via OOF**: confident learning ([Northcutt et al., JAIR 2021](https://arxiv.org/abs/1911.00068)). Lumbar 2nd place removed samples where |OOF − label| ≥ 0.8 (+1 % LB) and trained 50/50 on labels and pseudo-labels (§2.1). **[opinion]** This is the top milestone-7 item. Train, take the 5-fold OOF, then (a) drop or down-weight confidently contradicted Derived Labels, or (b) blend them with the OOF as soft targets (self-distillation), and retrain.
- **Validation with 58 Labelled Studies [opinion]**: with 9 MCL positives and 49 negatives at a true AUC of 0.80, the Hanley–McNeil standard error is ≈ 0.09. Arithmetic: Q1 = 0.8/1.2 = 0.667, Q2 = 2·0.64/1.8 = 0.711; var = (0.16 + 8·0.027 + 48·0.071)/(9·49) ≈ 0.0086. Macro-averaging 12 correlated Findings shrinks that, but not to the ~0.005 level that separates most architecture choices. So: select models on Derived-Label CV (grouped by Study, stratified on Derived Label counts) over the 4 349 Report-only Studies. Use the 58 only as a coarse external check and to measure Derived-Label accuracy per Finding. Do not tune on them.
- **Pretrain on Derived Labels, then calibrate on the 58?** AUC ignores monotone calibration, so a calibration step on the 58 buys nothing for the metric **[opinion]**. Fine-tuning on 58 Studies risks overfitting. At most, use them to choose between two label rules.

## 6. Libraries

"Kaggle" means `env/docker/kaggle-runtime.txt`, and "ours" means `env/docker/requirements.txt` / `requirements.lock.txt`.

| Library | Wheel type | Compiled CUDA? | In Kaggle Runtime | In our image | Note |
|---|---|---|---|---|---|
| timm | pure Python (`timm-1.0.30-py3-none-any.whl` latest; [PyPI](https://pypi.org/project/timm/)) | No | **1.0.26** | 1.0.26 | Same version both sides. DINOv3 needs ≥ 1.0.20: satisfied. |
| torchvision | cu128 build | Prebuilt | 0.25.0+cu128 | cu128 index (Dockerfile) | Video models `r3d_18` (33.4 M params, 40.7 GFLOPs @ 16×112×112; [docs](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html)). |
| MONAI 1.6.0 | `monai-1.6.0-py3-none-any.whl`, `torch>=2.8` ([PyPI](https://pypi.org/project/monai/)) | Only with `BUILD_MONAI=1` ("not compiled by default"; [install doc](https://github.com/Project-MONAI/MONAI/blob/dev/docs/source/installation.md)) | **No** | No | Would need its wheel uploaded as a Kaggle dataset. **[opinion]** Only needed for 3D nets; timm + a few lines covers the 2.5D path. |
| einops | pure Python | No | 0.8.2 | No | Optional convenience. |
| transformers | pure Python | No | 5.0.0 | No | Only if loading DINOv3/HF models outside timm. |
| kornia | pure Python | No | 0.8.3 | No | GPU augmentations, if wanted. |
| albumentations | pure Python | No | 2.0.8 | 2.0.8 | Already pinned. |
| **flash-attn** | **sdist only** (`flash_attn-2.8.3.post1.tar.gz`) | **Yes: CUDA build** | No | No | **FLAG**: FA-2 supports "Ampere, Ada, or Hopper"; T4 needs a separate `flash-attention-turing` repo ([README](https://github.com/Dao-AILab/flash-attention)). Use torch's built-in `scaled_dot_product_attention` instead. |
| **mamba-ssm**, **causal-conv1d** | **sdist only** | **Yes: CUDA build** | No (the Kaggle `mamba==0.11.3` is an unrelated BDD test runner, [PyPI](https://pypi.org/project/mamba/)) | No | **FLAG**: needs a build for torch 2.10 cu128 and a wheel upload. Lumbar 1st: Mamba < bi-LSTM. Skip. |
| apex, MinkowskiEngine | source builds | **Yes** | No | No | **FLAG**: not needed. torch AMP replaces apex. |
| nvidia-nvimgcodec-cu12 | prebuilt | Prebuilt | 0.7.0.11 | No | Possible GPU JPEG 2000 decode on Kaggle. Whether pydicom can use it: **UNVERIFIED**. |

## 7. Inference budget on the Kaggle Runtime [opinion, with arithmetic]

**Test size.** ~1 300 Studies × 5.53 Series = ~7 200 Series. × 33.6 mean Slices = **~242 k Slices**. × 695 KB = **~168 GB** of DICOM, the same as 1 300/4 407 × 569 GB. Assumption: the hidden test looks like train.

**GPU**, per model, on 2× T4. Assume ~25 % of the 65 TFLOPS FP16 peak for ConvNeXt, i.e. ~16 TFLOPS per GPU (**UNVERIFIED**; measure):

| Model | GFLOPs per Slice at 256² (= 2 × GMACs × (256/native)²) | Total for 242 k Slices | Time on 1 T4 | 2 T4 |
|---|---|---|---|---|
| ConvNeXt-T | 2 × 4.5 × 1.306 = 11.8 | 2.8 PFLOP | ~3 min | ~1.5 min |
| ConvNeXt-S | 2 × 8.7 × 1.306 = 22.7 | 5.5 PFLOP | ~6 min | ~3 min |
| EfficientNetV2-S (depthwise; assume 10 % of peak) | 2 × 5.4 × 0.728 = 7.9 | 1.9 PFLOP | ~5 min | ~2.5 min |
| r3d_18 at 32×256×256 per Series | 40.7 × 2 × 5.22 = 425 per Series × 7 200 | 3.1 PFLOP | ~5 min at ~10 TFLOPS | ~2.5 min |

At 384² every 2D row is ×2.25. With K=24 resampled Slices instead of all Slices, the 2D rows shrink by 24/33.6. A 5-fold × 2-backbone ensemble at 256² is ~10× one model: roughly 15–45 min of GPU time.

**DICOM read + decode on the CPU.** This is the part that must be measured:

- **I/O**: 168 GB takes ~28 min at 100 MB/s and ~6 min at 500 MB/s. Kaggle input read speed: **UNVERIFIED**.
- **Decode**: the local download holds only Explicit VR LE (`docs/competition/README.md`), which is parse + memcpy. With a guessed 5–10 ms per Slice (512²–960² uint16, pydicom) on an assumed 4 CPU cores (**UNVERIFIED**): 242 k × 10 ms / 4 ≈ 10 min.
- **If the hidden test uses JPEG 2000**: with an assumed ~50 ms per Slice (openjpeg), that becomes ~50 min.
- Resize to 256² (OpenCV) adds ~1 ms per Slice.
- **Total**: ~15–90 min, likely larger than the GPU time of a single model.

**Conclusions.**

- The 9 h limit is not binding for anything in §8.
- For the efficiency track, the levers are: decode only the K Slices the model uses (the index is known from the Slice count before any decode), overlap decode with GPU in a DataLoader, and keep one or two models.
- Reading only the Slices we sample saves I/O too: 24/33.6 ≈ 71 % of the bytes.

## 8. Recommendation [opinion]

### Milestone 5 baseline

- **Encoder**: `convnext_tiny.in12k_ft_in1k` (timm 1.0.26, Apache-2.0), shared across all Series, `drop_path_rate` 0.2, gradient checkpointing, trained under `torch.compile`. Revised 2026-10-02 from `fb_in22k_ft_in1k` by `docs/research/backbone-starting-point.md`: same architecture, +1.3 top-1, and stable at 288 px where the `fb` weights drop to 78.95. A/B against `convnextv2_tiny.fcmae_ft_in22k_in1k` and `convnext_tiny.dinov3_lvd1689m` (2 seeds each) in milestone 5.
- **Input**: 256² Cache, per-Series intensity already normalised to uint8 in the Cache. **K = 24** Slices per Series, resampled uniformly over the full Series with ±1 index jitter in training. **2.5D**: channels = Slices (i−1, i, i+1) of the resampled stack. Train augmentations: ShiftScaleRotate (±15°, ±10 %), RandomBrightnessContrast, CoarseDropout. Keep horizontal flip and Slice-order reversal **off** until checked. On Sag and Cor they can swap medial and lateral compartments, and the Findings distinguish Medial vs Lateral (Meniscus, OA). Whether laterality can be inferred is an open question.
- **Slice aggregation**: 1-layer bi-GRU (hidden 256 per direction) → attention-MIL pool → Series token (512), plus a learned Series Descriptor embedding (6 values).
- **Study aggregation**: 12 learnable Finding queries, single-head cross-attention over ≤ 8 Series tokens (key padding mask) → 12 logits.
- **Loss**: BCE with soft Derived Labels (uncertain = masked or prior, per Finding; decided in the Derived Labels note). No `pos_weight`.
- **Training**: AdamW, lr 2e-4 for the head and 5e-5 for the encoder, cosine schedule with 1 epoch warmup, **10 epochs**, bf16 autocast, DDP on 4 GPUs with `NCCL_CUMEM_ENABLE=0`, batch 2–4 Studies per GPU.
- **Validation**: 5-fold CV grouped by Study on the Report-only Studies, scored by macro AUC against Derived Labels. The 58 Labelled Studies are an external check (all folds' models averaged).
- **Submission**: 5-fold ConvNeXt-T in fp16 on 2× T4. Decode only the sampled Slices.

Rough cost on 4× A5000:

- Per epoch: 24 371 Series × 24 Slices × ~35 GFLOPs (3× the forward) ≈ 20 PFLOP.
- A5000 bf16 throughput: assume ~30 effective TFLOPS per GPU (**UNVERIFIED**; measure). That gives ~3 min per epoch, ~30 min per fold, and ~2.5 h for 5 folds.

### Milestone 7, ranked

1. **OOF label denoising / self-distillation** (lumbar 2nd: +1 % LB; confident learning). Cheapest large gain when labels are noisy, and it reuses the baseline's OOF.
2. **Backbone and resolution diversity**: in the order of `docs/research/backbone-starting-point.md`, CoAtNet `coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`, DINOv2 ViT-S/14, `tf_efficientnetv2_s.in21k_ft_in1k`, and a 384² Cache, then average the ensemble. Lumbar 3rd reached its best score by averaging 30 diverse models. Lumbar 1st and 5th place saw no gain from bigger backbones, so prefer diversity over size.
3. **Frozen DINOv2 (Apache-2.0) Slice features + the same attention aggregator** as a cheap ensemble member (AnyMC3D, Raptor). After one feature extraction pass it trains in minutes, which also makes it a fast testbed for Derived-Label variants.

Also worth one ablation each: max-pool vs GRU+attention within a Series, K = 16 / 24 / 32, and per-plane late fusion vs Finding queries.

## Open questions (to measure or check)

1. **Kaggle-side decode and I/O**: time to read and decode N Slices from `/kaggle/input` with pydicom (Explicit VR LE), and with the uploaded pylibjpeg wheels on a JPEG 2000 reference file. Also the Kaggle GPU notebook's CPU count and RAM. This sets the real inference budget (§7).
2. **T4 throughput** of ConvNeXt-T/S and EfficientNetV2-S at 256² and 384², fp16 and channels_last, batch 64–256. Check that a bf16-trained checkpoint is numerically fine in fp16 on the T4.
3. **A5000 training throughput** for the baseline (Studies/s per GPU, peak memory with 120 images per Study and gradient checkpointing), to confirm ~3 min per epoch.
4. **Laterality and flips**: do the DICOM tags (86 allow-listed) carry laterality or patient orientation? Are horizontal flip and Slice reversal safe for the Medial vs Lateral Findings?
5. **Per-plane usefulness**: which Series Descriptor carries which Finding? Read it off the Finding-query attention weights once the baseline trains. This also answers the PLAN open question on Series selection.
6. **Seed variance of CV** on Derived Labels: train the baseline with 3 seeds to learn the noise floor before trusting any ablation (brain-tumour lesson).
7. **The competition forum** (§2.5): someone with permission should read the host's rulings on external data and weight licences (DINOv3, CC-BY-NC weights, MRNet/OAI) and the ablation threads ("Scaling the encoder bought us nothing", "Best single-model score", "RSNA Raptor Weights"). They may change the ranking in §8.
8. **OrthoFoundation weights**: are they public, and under what licence? They are the only knee-MRI-pretrained backbone found.
9. **Hidden test transfer syntaxes and corrupt DICOMs**: the forum has a thread on corrupted DICOMs in the test set (unread). The Submission's decode path needs a per-Slice try/except with a fallback.
