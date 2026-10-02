# Research: NV-Reason-CT for knee MRI

Date: 2026-09-25. Scope: what NVIDIA's NV-Reason-CT is, its licence and requirements, and whether it helps this project in three ways: (a) as an image encoder for knee MRI Series, (b) for Derived Labels from Reports, (c) not at all. Primary sources only: the NVIDIA blog post, the Hugging Face model card and `requirements.txt`, the GitHub repository, the arXiv paper, the OpenMDW-1.1 licence text, the Qwen3.5-4B model card and the OSI licence list. Anything without a primary source is marked **UNVERIFIED**, and my own conclusions are marked **[opinion]**. Nothing was installed, downloaded or run. `docs/research/models.md` covers encoders and aggregation in general, and this note does not repeat it.

Facts about this project come from `docs/competition/README.md`, `docs/competition/rules.md`, `docs/PLAN.md`, `docs/experiments/000-data-audit.md` and `env/docker/kaggle-runtime.txt`, and they are cited by path.

## Summary

- **What it is**: a generative 3D vision-language model for **chest and abdominal CT only**. It pairs a Primus 3D ViT (initialised from COLIPRI) with a **Qwen3.5-4B** language model, 4.69B parameters in total. The input is one CT volume in NIfTI, resampled to **2 mm isotropic** and cropped to **192³ voxels** (384 mm cube), which gives 13 824 visual tokens. The output is text: structured reports, chain-of-thought and VQA answers. It was trained on ~550 k QA examples from 70 111 CT volumes (CT-RATE, NIH, CancerVerse). **No MRI** is mentioned anywhere. ([blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/), [model card](https://huggingface.co/nvidia/NV-Reason-CT), [arXiv 2609.27511](https://arxiv.org/abs/2609.27511))
- **Result**: on CT-RATE (18 labels, Yes/No prompt, no task-specific training) it reports macro-F1 0.614 and macro-AUROC 0.871, against 0.870 for VoxelFM and 0.861 for Pillar-0 ([model card](https://huggingface.co/nvidia/NV-Reason-CT)). The AUROC gap to an image-only 3D encoder is 0.001.
- **Licence**: weights and code are under **OpenMDW-1.1** ([model card](https://huggingface.co/nvidia/NV-Reason-CT), [repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)). It is permissive: commercial use is allowed, outputs are unrestricted, and redistribution needs the licence and notices kept. Rights end if you sue over patents or copyright ([licence text](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1)). The download is not gated. **It is not on the [OSI approved list](https://opensource.org/licenses)**, which matters for the rules' "Use of Open Source" clause (§4).
- **Verdicts [opinion]**:
  - (a) **Not useful as an image encoder.** It was trained on CT, and its 2 mm isotropic grid throws away the sub-millimetre in-plane detail that knee Findings depend on. It has no MRI training. On a T4 it could not process ~7 200 test Series within 9 h.
  - (b) **Not useful for Derived Labels in its NV-Reason-CT form.** Its LLM was fine-tuned on English CT text, and the repo documents no text-only path. The **general Qwen3.5 family it is built on is a good candidate**: Apache-2.0, "201 languages and dialects", and the 4B model fits one A5000. Use that directly.
  - (c) **Overall: not useful for this project.** The one transferable idea is the paper's scoring protocol, where a Yes/No prompt is scored by a softmax over the first-token logits. That gives a soft Derived Label from any instruction LLM.

## 1. What NV-Reason-CT is

### 1.1 Architecture

| Part | Detail | Source |
|---|---|---|
| Vision encoder | Primus 3D ViT, initialised from COLIPRI; 8×8×8 non-overlapping patches; 24×24×24 = 13 824 tokens of 864 dims; 3D grid coordinates passed to the LLM via 3D MRoPE | [blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/), [paper](https://arxiv.org/html/2609.27511) |
| Projector | Learned, 864 → 2 560 dims, "without spatial merging" (all 13 824 tokens go into the LLM) | [paper](https://arxiv.org/html/2609.27511) |
| LLM | Qwen3.5-4B | [model card](https://huggingface.co/nvidia/NV-Reason-CT) |
| Size | 4.69B total, 4.35B in the CT pathway ("excluding 2D vision encoder", i.e. Qwen3.5's own image tower is shipped but unused); BF16 safetensors | [model card](https://huggingface.co/nvidia/NV-Reason-CT) |
| Vision encoder size alone | **UNVERIFIED** (not stated in the card or the paper page) | |

### 1.2 Input

- One CT volume as `.nii` / `.nii.gz`, values in Hounsfield units. Preprocessing clips to [−1000, 1000] HU and scales to [−1, 1]. The volume is resampled to 2 mm isotropic, then an anatomy-aware crop takes 192³ voxels (384 mm per side) of "chest" or "abdomen" ([paper](https://arxiv.org/html/2609.27511), [repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)). The region argument accepts only those two values in the documented CLI: `inference.py <file> --region chest`.
- There are no DICOM, no MRI and no multi-Series inputs. One call takes one volume plus a text prompt.

### 1.3 Training data and method

- ~550 000 instruction examples from 70 111 unique CT volumes: CT-RATE 47 149 cases, NIH internal 15 991, CancerVerse 22 720. Chest 62 613 and abdomen 36 924 (the cards count some volumes under both). Labels mix radiologist reports, reasoning annotations, anatomy and severity QA, refusals and synthetic reasoning distilled from LLMs ([model card](https://huggingface.co/nvidia/NV-Reason-CT), [blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/)).
- Two stages: SFT on radiologist reasoning, then GRPO with an anatomy-aware reward ([blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/)). Training used 16 nodes × 8 H100 ([paper](https://arxiv.org/html/2609.27511)).
- Report language: English. None of the sources mentions multilingual training.

### 1.4 Outputs

Text only: structured reports covering 60+ abnormalities (30 chest, 29 abdominal), a reasoning trace followed by a short answer, and multi-turn follow-up. Up to 4 096 generated tokens, with thinking on by default ([blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/), [repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)). There is no documented embedding or feature-extraction API.

### 1.5 Software and hardware

- HF `requirements.txt`: `transformers==5.6.2`, `torch`, `monai>=1.5.1`, `nibabel>=5.3.3`, `dynamic-network-architectures==0.4.3`, `timm`, `einops`, `safetensors`, `scipy`, `numpy`, `Pillow` ([file](https://huggingface.co/nvidia/NV-Reason-CT/resolve/main/requirements.txt)). The repo adds TRL 1.2.0, Accelerate 1.13.0 and `flash-attn==2.8.3` "required for training" ([repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)). Inference runs with SDPA attention ([blog](https://developer.nvidia.com/blog/introducing-nv-reason-ct-open-3d-ct-vlm-for-radiologist-chain-of-thought-reasoning/)). The card also lists vLLM, SGLang and Docker.
- The Kaggle Runtime has `transformers==5.0.0` (`env/docker/kaggle-runtime.txt`), not 5.6.2. Whether the model loads on 5.0.0: **UNVERIFIED**.
- Tested GPUs: H100 and L40S, in BF16. **No memory figure is published** ([model card](https://huggingface.co/nvidia/NV-Reason-CT)). The blog shows a `torch_dtype=torch.float16` option. Whether fp16 is numerically safe for a BF16-trained model: **UNVERIFIED**.

## 2. Reported results

| Benchmark | Protocol | NV-Reason-CT | Baselines |
|---|---|---|---|
| CT-RATE, 18 labels | Yes/No prompt, thinking off, AUROC from "a two-way softmax to the Yes and No logits at the first generated position" | macro-F1 0.614, macro-AUROC 0.871 | VoxelFM 0.581 / 0.870; Pillar-0 0.544 / 0.861 |

Sources: [model card](https://huggingface.co/nvidia/NV-Reason-CT), [paper](https://arxiv.org/html/2609.27511). The blog also claims it beats CT-CLIP, Merlin and ClinFusion-8B, a 50 % cut in interpretation and reporting time in an expert evaluation, and a reader study accepted at RSNA 2026. Nothing is reported on MRI, on musculoskeletal images, or for the vision encoder alone (no linear probe).

**[opinion]** In classification AUROC the whole 4.7B generative model is level with an image-only 3D encoder (0.871 vs 0.870). Its gains are in report generation and reasoning, which our metric does not score.

## 3. Uses for this project

### 3.a As an image encoder for knee MRI Series — [opinion] not useful

1. **Domain gap.** It was trained only on chest and abdominal CT with fixed HU windowing. MRI intensities have no absolute scale, and our Cache stores them as per-Series uint8. No source mentions MRI or musculoskeletal data. Its "prior" of lungs, liver and vessels does not carry over to menisci, ligaments or cartilage.
2. **Geometry.** The encoder expects a 2 mm isotropic cube of 384 mm per side. A knee Series has a field of view of roughly 140–180 mm (**UNVERIFIED** for this dataset; measurable from the DICOM `PixelSpacing` tags) and median 30 Slices (`docs/experiments/000-data-audit.md`), which are thick and anisotropic. At 2 mm, the in-plane field fills only ~70–90 of the 192 voxels. That drops the Cache's 256² down to ~80², losing roughly 10× in pixel count per Slice. Meniscus tears and ligament fibres are millimetre-scale. Resampling at finer spacing would break the positional prior the encoder was trained with. The encoder also expects one volume, while a Study has 3–14 Series in different planes and contrasts.
3. **No feature interface.** The repo exposes text generation only. Getting embeddings means hooking into the ViT or the LLM hidden states, and then fine-tuning a 3D ViT of unknown size on 4× A5000 with ~4 k noisily labelled Studies. `docs/research/models.md` §2 notes that 3D CNNs and ViTs already lost to 2D encoders in comparable Kaggle MRI competitions.
4. **Cost on the Kaggle Runtime.** Rough arithmetic, not measured: one prefill of 13 824 visual tokens through a 4.35B model costs about 2 × 4.35e9 × 13 824 ≈ 120 TFLOP. At ~16 effective TFLOPS per T4 (25 % of its 65 TFLOPS FP16 peak, the same assumption as `docs/research/models.md` §1) that is ~7–8 s per Series. For ~7 200 test Series (`docs/research/models.md` Summary) that is ~15 GPU-h, or ~7.5 h on 2× T4, before any DICOM decoding or ensembling. That would use up the 9 h limit (`docs/competition/README.md`) and rule out the efficiency track. The weights alone are ~9.4 GB in 16-bit (4.69B × 2 bytes), so they probably fit on a 16 GB T4. Activations and KV cache for a 13.8 k-token prefill: **UNVERIFIED**. T4 is Turing, which has no bf16 path and no FlashAttention-2 (`docs/research/models.md` Summary). The encoder alone (without the LLM) would be much cheaper, but points 1–3 still apply.

### 3.b For Derived Labels from Reports — [opinion] not this model; use its base LLM family instead

What is needed: read 4 349 + 58 Reports in nine languages (en 1 736, es 683, tr 546, hr 404, el 321, de 262, bg 220, nl 153, fr 81; `docs/experiments/000-data-audit.md`) and give each of the 12 Findings a positive / negative / uncertain value. This runs at training time only, on 4× A5000. The Report never reaches inference (hard rule 8).

- **NV-Reason-CT's LLM is the wrong copy of Qwen3.5-4B.** It was fine-tuned on English chest and abdominal CT text and reasoning, then RL-tuned to answer about CT images. There is no documented text-only path ([repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)), and none of the sources claims multilingual ability. Knee vocabulary in Croatian or Greek gains nothing from this fine-tune, and the fine-tune may have eroded multilingual skill (**UNVERIFIED**; untested).
- **The base model is a good fit.** Qwen3.5-4B is Apache-2.0, lists "201 languages and dialects", runs 262 144 tokens of context, and has a switchable thinking mode (`enable_thinking: False`) ([model card](https://huggingface.co/Qwen/Qwen3.5-4B)). 4B parameters in bf16 is ~8–9 GB and fits one A5000 (24 GB, Ampere, bf16). A Report is short, so four GPUs can run four processes in parallel. Is the card's note that it needs transformers from the `main` branch still current, and does it matter in our image: **UNVERIFIED**. A larger member of the same family, or a Gemma or Llama model split across two A5000s, may read the rarer languages (hr, bg, el) better. Their sizes, licences and language coverage were not checked here. **UNVERIFIED**.
- **The idea worth borrowing** is NV-Reason-CT's AUROC protocol ([paper](https://arxiv.org/html/2609.27511)): thinking off, one Yes/No question per Finding, P(yes) = softmax(logit_Yes, logit_No) at the first generated token. This gives a **soft** Derived Label directly, which suits the soft-BCE plan (`docs/research/models.md` §8), and "uncertain" becomes a probability band rather than a third string to parse. The 58 Labelled Studies can pick thresholds or check calibration per Finding.
- **[opinion] Comparison to the other options in `docs/PLAN.md`** (keyword rules, translation, multilingual model): an instruction LLM with first-token scoring is the least engineering across nine languages. Its weakness is negation and hedging in rarer languages, and only the 58 Labelled Studies can measure that. Run it alongside a cheap English-keyword baseline on the en subset so there are two sources to compare.

### 3.c Verdict — [opinion] not useful for this project

Nothing in NV-Reason-CT fits a knee MRI classifier scored by AUC under a 9 h T4 budget. Its value is CT reasoning and report text, and our metric does not reward that. The only takeaways are its base LLM (Qwen3.5, which needs no NVIDIA involvement) and the Yes/No logit-scoring trick.

## 4. Competition rules

- **External models are allowed** "unless specifically prohibited by the Host". They must be "reasonably accessible to all" and of "minimal cost" (`docs/competition/rules.md` §6). NV-Reason-CT and Qwen3.5 are both free, ungated downloads from Hugging Face, so they qualify. Whether the host has ruled on specific models in the forum: not read.
- **Winner licence** (§5): the winning Submission and its code go under CC-BY-NC 4.0. There is an exemption for "pretrained models with an incompatible license", so OpenMDW weights would not block a win.
- **Use of Open Source** (General Rules): open-source code "used in the model to generate the Submission" must be under an OSI-approved licence that does not limit commercial use. **OpenMDW-1.1 is not on the [OSI list](https://opensource.org/licenses)**. News reports say it was submitted to OSI in August 2026 with no decision yet ([betanews](https://betanews.com/article/linux-foundation-openmdw-osi-license/), [LWN](https://lwn.net/Articles/1089251/); secondary sources). The NV-Reason-CT repository's code is OpenMDW-1.1 ([repo](https://github.com/NVIDIA-Medtech/NV-Reason-CT)), so vendoring its preprocessing or inference code into our pipeline is a compliance risk. Qwen3.5 (Apache-2.0) with plain `transformers` (Apache-2.0) avoids the question.
- **[opinion]** Derived Labels generate the training targets, so an LLM used for them is arguably "used to generate the Submission" even though it never runs on Kaggle. Choose an OSI-licensed stack for it. Apache-2.0 Qwen3.5 does that.

## Open questions

1. **Derived-Label LLM choice**: measure Qwen3.5-4B first-token Yes/No scoring per Finding and per language against the 58 Labelled Studies. Compare it with one larger multilingual instruction model split across two A5000s. Sizes, licences and languages of the candidates are still to be checked from their cards.
2. **Qwen3.5 in the Training Container**: does the transformers version in our image load Qwen3.5 (the card asked for `main` at release)? Adding a text-only LLM stack to `env/docker/requirements.txt` is a milestone 6 decision.
3. **Knee field of view and Slice spacing** from the DICOM tags (`PixelSpacing`, `SliceThickness`). §3.a's resolution argument uses a typical figure, not this dataset's.
4. **OpenMDW's OSI status**: only matters if NVIDIA code is ever used in the Submission. Re-check the OSI list before relying on any OpenMDW component.
5. **Host rulings on external models and licences**: the forum threads listed in `docs/research/models.md` §2.5 are unread.
