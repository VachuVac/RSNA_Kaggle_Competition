# Research: the 2D Slice encoder (backbone)

Date: 2026-09-25. Scope: which 2D image backbone should encode each Slice (2.5D, 3 neighbouring Slices as RGB) in the per-Series encoder. The question is whether anything released since ConvNeXt V1 beats `convnext_tiny.fb_in22k_ft_in1k` for this task. This note extends `docs/research/models.md` §3.2 (candidate encoders) and §8 (recommendation) and does not repeat its prior art (§2), aggregation (§4) or inference budget (§7). Primary sources only: papers (arXiv, ar5iv for pre-2024 papers), official repositories and their LICENSE files, Hugging Face model cards and the HF model API, and timm's own source, release notes and results CSVs at tag `v1.0.26`. Anything without a primary source is marked **UNVERIFIED**, and my own conclusions are marked **[opinion]**. No weights were downloaded and nothing was installed. Two kinds of numbers were produced on this machine from random-init models in the installed `timm==1.0.26`: GMAC counts (`torch.utils.flop_counter`) and a throughput check on one A5000 (§4). Kaggle write-ups of other competitions could not be read in this session (permission-blocked, like this competition's forum), so Kaggle prior art is limited to what `models.md` §2 already has plus winners' GitHub repositories.

## Summary

> **Revised 2026-10-02** by `docs/research/backbone-starting-point.md` (§7 lists the corrections). The ConvNeXt V2 rejection below does not hold as stated: the ~2× slowdown is eager-mode only (1.12–1.24× under `torch.compile`), the licence is not a blocker under the competition's own CC-BY-NC 4.0 terms, and "not better at Tiny" was never tested. The baseline checkpoint is now `convnext_tiny.in12k_ft_in1k`.

- **Keep ConvNeXt-T as the baseline, but consider swapping the checkpoint to `convnext_tiny.in12k_ft_in1k` [opinion].** Same architecture, Apache-2.0, and 84.19 % vs 82.90 % top-1 at 224. The Facebook `fb_in22k_ft_in1k` tiny weights also drop to **78.95 % at 288** while the timm `in12k` weights *rise* to 84.45 % ([timm results-imagenet.csv @ v1.0.26](https://github.com/huggingface/pytorch-image-models/blob/v1.0.26/results/results-imagenet.csv)). We run at 256–384, so resolution stability matters. Fine-tuning will close some of the gap. Whether it closes all of it is untested, so this is a one-line A/B for milestone 5.
- **ConvNeXt V2 (Jan 2023) is not worth it here.** (1) Its official weights are **CC-BY-NC-4.0**: "released under the MIT license except ImageNet pre-trained and fine-tuned models which are licensed under a CC-BY-NC" ([README](https://github.com/facebookresearch/ConvNeXt-V2#license), [LICENSE](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE)). timm's copies carry the same licence ([card](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k)). (2) At Tiny size it is +1.0 top-1 over V1-in22k at 224 but *below* timm's V1-in12k (83.90 vs 84.19). The paper's own ablation says the gain from FCMAE + GRN is "bigger with a larger model" ([arXiv 2301.00808](https://arxiv.org/abs/2301.00808), Table 3). (3) GRN makes it **~2× slower** at identical GMACs: 936 vs 1 743 Slices/s inference and 245 vs 567 training on our A5000 (§4). The timm 4090 benchmark agrees (731 vs 1 647 /s). (4) I found no medical or small-data transfer evidence for it. The rules would probably let us use the NC weights (§5), but they would buy nothing.
- **DINOv3 ConvNeXt-T (`convnext_tiny.dinov3_lvd1689m`, in timm 1.0.26) is the most interesting new drop-in.** It has the same architecture and FLOPs as our baseline and is distilled from the ViT-7B. In frozen evaluation it trails supervised in22k ConvNeXt-T in-distribution at 256 (IN-ReaL 86.6 vs 87.3). It is far more robust (IN-R 73.7 vs 45.0) and much better on dense tasks (ADE20k 42.7 vs 24.8 mIoU), and unlike the supervised model it does not degrade at 512 ([DINOv3 paper, Table 15](https://arxiv.org/html/2508.10104v1)). On chest X-rays, DINOv3 init was best at 512² "especially with ConvNeXt-B", but not consistently better than DINOv2 at 224², and "ConvNeXt-B remained superior to ViT-B/16" ([arXiv 2510.07191](https://arxiv.org/abs/2510.07191)). Licence: custom "DINOv3 License" (not OSI; commercial use allowed; trade-control terms). The timm copy is **not gated** on HF, while Meta's copy is gated ("manual") (HF API, §5).
- **Everything added to timm in 2025–2026 is either a mobile/CPU model, a huge VLM vision tower, or non-commercial** (§2). None is a better 20–50 M-parameter fine-tuning backbone. The families that need a newer timm than 1.0.26 are EUPE ConvNeXt (≥ 1.0.28, **FAIR non-commercial research licence**), iFormer and EfficientViM (1.0.30, MIT), and LowFormer, CPUBone and LCNetV2 (1.0.29). None of them justifies bumping timm.
- **Transfer evidence still favours supervised or large-data ConvNets at this scale.** Battle of the Backbones: "Among smaller backbones, ConvNeXt-Tiny and SwinV2-Tiny emerge victorious, followed by DINO ViT-Small", and supervised ConvNets pretrained on large sets "still perform best on most tasks" ([arXiv 2310.19909](https://arxiv.org/abs/2310.19909)). On MedMNIST+, fine-tuned CNNs beat fine-tuned ViTs, including EVA-02, CLIP, DINO and SAM ViT-B ([arXiv 2404.15786](https://arxiv.org/abs/2404.15786)). A second MedMNIST study found the opposite with tuned learning rates (DINOv2 ViT-B/14 best; [arXiv 2501.14685](https://arxiv.org/abs/2501.14685)). RSNA 2023 Abdominal Trauma 1st place used 2.5D CoaT-Lite-Medium (best single model) and EfficientNetV2-S with a GRU at 384² ([repo](https://github.com/Nischaydnk/RSNA-2023-1st-place-solution)).
- **Excluded for engineering reasons.** InternImage: DCNv3 prebuilt wheels exist only for torch 1.11–1.12 ([releases](https://github.com/OpenGVLab/InternImage/releases/tag/whl_files)). TransNeXt: optional CUDA extension, not in timm, IN-1k weights only. Vision-Mamba models need `mamba-ssm` (sdist only, `models.md` §6). MambaOut has no SSM and is pure PyTorch, so it stays in.
- **[opinion] Verdict.** Baseline: ConvNeXt-T. A/B the checkpoint `in12k_ft_in1k` vs `fb_in22k_ft_in1k` in milestone 5 and keep the winner. Ensemble diversity for milestone 7: (1) **`tf_efficientnetv2_s.in21k_ft_in1k`** (Apache-2.0; BatchNorm, depthwise MBConv, a different inductive bias; lumbar 1st/3rd and RSNA 2023 1st place); (2) **`convnext_tiny.dinov3_lvd1689m`** (different pretraining, same code path, zero engineering). If the DINOv3 licence is ruled out, use `caformer_s18.sail_in22k_ft_in1k` (Apache-2.0; lumbar 4th/5th) instead.

## 1. What decides the ranking

From `models.md` §1 and §7 and `env/docker/*`:

- **Fine-tuning end to end on ~4 400 Studies with noisy Derived Labels.** About 24 Slices × ~5.5 Series per Study, so ~0.6 M Slice views per epoch. The images are highly correlated, though, so the effective sample size is closer to thousands than millions **[opinion]**. Evidence of transfer to medical or small-data fine-tuning beats ImageNet top-1.
- **Resolution 256² (maybe 384²), grayscale MRI.** A backbone must accept both without a fixed-size constraint, or with one that is cheap to handle.
- **Training: 4× A5000 (Ampere), bf16. Inference: 2× T4 (Turing, sm75), fp16, no bf16 tensor cores, no FlashAttention-2.** `models.md` §7 shows the 9 h limit does not bind any candidate here. T4 speed matters mainly for the efficiency prize.
- **Library pin:** `timm==1.0.26` in both `env/docker/requirements.lock.txt` and `env/docker/kaggle-runtime.txt`. timm is pure Python (`models.md` §6), so a newer wheel could be attached as a Kaggle dataset, but it would have to buy something.
- **No compiled CUDA extensions** unless there is a prebuilt wheel for torch 2.10 cu128 (`models.md` §6).

## 2. What timm added in 2025–2026, and what 1.0.26 has

Source: the "What's New" section of timm's [README on `main`](https://github.com/huggingface/pytorch-image-models/blob/main/README.md) (Sept 2025 → 22 Sept 2026), plus a diff of `timm/models/` between tag [`v1.0.26`](https://github.com/huggingface/pytorch-image-models/tree/v1.0.26/timm/models) and `main` via the GitHub API. Release dates: 1.0.26 on 23 Mar 2026, 1.0.27 on 8 May, 1.0.28 on 10 Jul, 1.0.29 on 27 Aug, 1.0.30 on 22 Sep 2026. Since 1.0.21 (Oct 2025), timm puts a `license` field in each pretrained cfg. The licences below come from that field in the installed 1.0.26 unless another source is linked.

| Added (timm news date) | Family | In 1.0.26? | Licence (cfg) | Relevance to us **[opinion]** |
|---|---|---|---|---|
| Sept 2025 (1.0.20) | DINOv3 ViT S/S+/B/L/H+/7B and ConvNeXt T/S/B/L (`*.dinov3_lvd1689m`) | Yes | `dinov3-license` | ConvNeXt-T/S are drop-ins (§3.3). |
| Oct 2025 | EfficientNet-X / -H B5 (AdamW vs Muon runs) | Yes | — | Nothing new at our size. |
| Dec 2025 | CSATv2 (DCT stem, 512–640 px, ~21 M) | Yes | — | Designed for high-res document or natural images; no transfer evidence. Skip. |
| Dec 2025 | "wee" differential-attention ViTs (`vit_dwee/dpwee/dlittle`, 81.7–83.2 %) | Yes | — | Small IN-1k ViTs. Skip. |
| Mar 2026 (1.0.26) | Hiera `F.sdpa` optimisation | Yes | — | Makes Hiera faster (§3.6). |
| Apr 2026 | Gemma4 ViT encoders (NaFlex) | 1.0.27+ | — | VLM tower, far too big. |
| May 2026 | **EUPE** ViT and ConvNeXt T/S/B (`convnext_*.eupe_lvd1689m`, DINOv3-style; [arXiv 2603.22387](https://arxiv.org/abs/2603.22387)) | **No (≥ 1.0.28)** | **`fair-noncommercial-research-license`** ([timm `convnext.py` on main](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/convnext.py)) | Plain ConvNeXt architecture, so the weights probably load into 1.0.26's `convnext_tiny` (**UNVERIFIED**). A non-commercial research licence is worse than DINOv3's. Skip. |
| May 2026 | TIPSv2 ViTs (DINOv2-style) | 1.0.28+ | UNVERIFIED | Image-text ViTs. Skip. |
| Aug 2026 | CPUBone, PP-LCNetV2, LingBot-Vision | 1.0.29+ | UNVERIFIED | CPU/mobile or large vision towers. Skip. |
| Aug 2026 | LowFormer | 1.0.29+ | UNVERIFIED | Mobile. Skip. |
| Sept 2026 | iFormer, EfficientViM (plain-PyTorch Mamba-like; "no mamba_ssm / causal_conv1d / Triton") | **No (1.0.30)** | MIT ([iformer.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/iformer.py), [efficientvim.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/efficientvim.py)) | Mobile-class models. Skip. |
| Sept 2026 | Qwen3-VL/3.5/3.8, DeepSeek-V4, Sapiens2 ViTs | 1.0.30 | — | VLM or human-centric towers. Skip. |

Families the brief asked about, and their status in timm 1.0.26 (checked with `timm.list_pretrained()` on the installed 1.0.26):

- **Present in 1.0.26**: `convnextv2_*` (26 tags), DINOv3 ConvNeXt/ViT (18), `tf_efficientnetv2_*` (17), `eva02_*` (21), SigLIP 2 (`vit_*_siglip_*.v2_webli` + NaFlex, 32), `hiera_*` (16), `mambaout_*` (12), `repvit_*` (13), `fastvit_*` (21), `mobilenetv4_*` (24), `nextvit_*` (12), `caformer_*` / `convformer_*` (20 + 20), `rdnet_*`, `coat_lite_*`, `vit_pe_core_*`, `aimv2_*`.
- **Not in any timm version**: InternImage, TransNeXt.

## 3. Candidates

### 3.1 Comparison table

How to read the columns:

- **GMACs@224**: counted locally on random-init timm 1.0.26 models with `torch.utils.flop_counter` (MACs = FLOPs / 2), backbone without the classifier head. Cross-check: ConvNeXt-T counts 4.45, and its [HF card](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k) says 4.5. At 256² multiply by ~1.31.
- **Params**: from `results-imagenet.csv` (with the 1k head) where listed, otherwise the local count without the head (marked ʰ).
- **Top-1**: from `results-imagenet.csv` @ v1.0.26 at the stated size, for context only.
- **A5000 /s**: inference Slices/s at 256², fp16 autocast, channels_last, batch 128, one GPU (§4).
- **256 fit**: "any" means any multiple of 32 works without arguments (a forward pass at 256 and 384 was tested locally). "fixed" means `img_size=` must be set at creation and position or window tables are resized.

| Model (timm tag) | Params (M) | GMACs@224 | Top-1 (%) @px | Weights licence | A5000 /s @256 fp16 | 256 fit | Medical / fine-tuning transfer evidence |
|---|---|---|---|---|---|---|---|
| `convnext_tiny.fb_in22k_ft_in1k` (current) | 28.6 | 4.45 | 82.90 @224; **78.95 @288** | Apache-2.0 | 1 743 | any | Lumbar 3rd/5th (`models.md` §2.1). BoB: best small backbone. |
| `convnext_tiny.in12k_ft_in1k` | 28.6 | 4.45 | **84.19 @224**; 84.45 @288 | Apache-2.0 | 1 743 | any | Same architecture. No direct medical evidence for this checkpoint. |
| `convnext_small.fb_in22k_ft_in1k` | 50.2 | 8.68 | 84.58 @224 | Apache-2.0 | 1 076 | any | Lumbar 1st/2nd/5th. Lumbar 1st: "convnext-large < convnext-base < convnext-small". |
| `convnextv2_tiny.fcmae_ft_in22k_in1k` | 28.6 | 4.45 | 83.90 @224 | **CC-BY-NC-4.0** | **936** | any | None found. |
| `convnextv2_nano.fcmae_ft_in22k_in1k` | 15.6 | 2.44 | 82.04 @224 | **CC-BY-NC-4.0** | not run | any | None found. |
| `convnext_tiny.dinov3_lvd1689m` | 27.8ʰ | 4.45 | n/a (feature model); frozen IN-ReaL 86.6 @256 | **DINOv3 License** (timm copy not gated) | 1 743 (same architecture) | any | Chest X-ray: DINOv3 + ConvNeXt best at 512 ([2510.07191](https://arxiv.org/abs/2510.07191)). MIDOG 2025: full fine-tune of DINOv3-ConvNeXt-T gave 0.935 balanced accuracy vs 0.949 for DINOv3-H+ LoRA, with "stronger overfitting to the training domain" ([2508.21041](https://arxiv.org/abs/2508.21041)). |
| `tf_efficientnetv2_s.in21k_ft_in1k` | 21.5 | 2.85 | 83.35 @300 | Apache-2.0 | 1 364 (bf16 2 141) | any | Lumbar 1st/3rd. RSNA 2023 Abdominal 1st (2.5D + GRU, 384²). |
| `caformer_s18.sail_in22k_ft_in1k` | 26.3 | 3.88 | 84.09 @224 | Apache-2.0 | 893 | any | Lumbar 4th and 5th. |
| `convformer_s18.sail_in22k_ft_in1k` | 26.8 | 3.94 | 83.77 @224 | Apache-2.0 | 815 | any | None found. |
| `mambaout_tiny.in1k` | 26.5 | 4.47 | 82.74 @224 | Apache-2.0 | 959 | any | None found. IN-1k only. |
| `nextvit_small.bd_ssld_6m_in1k` | 31.8 | 5.76 | 84.87 @224 | Apache-2.0 | 1 694 | any | None found. Designed for TensorRT deployment. |
| `hiera_small_abswin_256.sbb2_e200_in12k_ft_in1k` | 34.4 | 5.92 | 84.91 @256 | Apache-2.0 (the MAE `hiera_*_224.mae*` tags are CC-BY-NC-4.0) | 1 183 | native 256; 384 fails without resizing the table | None found. |
| `eva02_small_patch14_336.mim_in22k_ft_in1k` | 22.1 | 5.51 | 85.77 @336 | MIT | 1 469 | fixed (patch 14: 256 → 18×18 grid) | MedMNIST+: fine-tuned EVA-02 ViT-B lost to CNNs ([2404.15786](https://arxiv.org/abs/2404.15786)). |
| `vit_small_patch16_dinov3.lvd1689m` | 21.6ʰ | 4.33 | n/a | DINOv3 License | 1 765 | any (RoPE) | DINOv3 medical benchmark (frozen, linear probe): strong baseline, "does not consistently follow the scaling law" ([2509.06467](https://arxiv.org/abs/2509.06467)). |
| `vit_base_patch16_siglip_256.v2_webli` (SigLIP 2) | 93.2ʰ | 23.4 @256 (bench CSV) | n/a | Apache-2.0 | not run | fixed 256 | None found. ViT-B is 4× ConvNeXt-T's compute. |
| `repvit_m2_3.dist_450e_in1k` | 23.7 | 4.52 | 83.75 @224 | Apache-2.0 | 949 | any | None found. Mobile, reparameterised. |
| `fastvit_sa24.apple_dist_in1k` | 21.6 | 2.87 | 83.37 @256 | **`fastvit-license`** (Apple custom); MobileCLIP variants `apple-amlr` | 876 | any | None found. |
| `mobilenetv4_conv_aa_large.e230_r384_in12k_ft_in1k` | 32.6 | 2.38 | 84.31 @384 | Apache-2.0 | 2 747 | any | None found. |
| `coat_lite_medium.in1k` | 44.6 | 9.77 | 83.60 @224 | Apache-2.0 | not run | fixed | **RSNA 2023 Abdominal 1st: best single model** (2.5D, 384²). |
| `rdnet_tiny.nv_in1k` | 23.9 | 5.03 | 82.81 @224 | Apache-2.0 | not run | any | Lumbar 4th. |
| `maxxvitv2_nano_rw_256.sw_in1k` | 23.7 | 4.67 | 83.11 @256 | Apache-2.0 | not run | native 256 (windows) | Lumbar 4th. |

Not in the table: InternImage and TransNeXt (§3.8); PE-Core, AIMv2 and VLM towers (big, CLIP-style; AIMv2 is `apple-ascl`); MaxViT, Swin and TinyViT (window sizes, covered in `models.md` §3.2).

### 3.2 ConvNeXt V1: which checkpoint

- Both `fb_in22k_ft_in1k` (Facebook, IN-22k supervised) and `in12k_ft_in1k` (trained by timm on its IN-12k subset) are Apache-2.0 in the timm cfg. The upstream [ConvNeXt repo](https://github.com/facebookresearch/ConvNeXt) is MIT.
- In timm's results CSV, the tiny `fb_in22k_ft_in1k` scores 82.90 at 224 and **78.95 at 288**. Every other ConvNeXt row rises from 224 to 288 (for example `convnext_small.fb_in22k_ft_in1k` goes 84.58 → 85.28, and `convnext_tiny.in12k_ft_in1k` goes 84.19 → 84.45). The DINOv3 paper reports the same kind of thing for supervised IN-22k ConvNeXts: "we found the supervised models to significantly degrade at resolution 512" (ConvNeXt-T IN-ReaL 87.3 → 83.0; [Table 15](https://arxiv.org/html/2508.10104v1)).
- **[opinion]** After end-to-end fine-tuning at 256 this matters less than those numbers suggest. Still, it is free to test: same architecture, same FLOPs, same licence, one config string. Run it as the first milestone-5 ablation, with ≥ 2 seeds (`models.md` Open question 6).

### 3.3 ConvNeXt V2: is it better than V1 in22k here, and is the licence usable?

**Is it better?** The evidence says no, not at Tiny size for our use.

- **ImageNet**: V2-T `fcmae_ft_in22k_in1k` scores 83.90 at 224, vs V1-T `fb_in22k_ft_in1k` 82.90 and timm's V1-T `in12k_ft_in1k` 84.19 (timm CSV). The V2 gain over the Facebook V1 checkpoint is +1.0, and timm's own V1 checkpoint beats both.
- **Where the gain comes from**: the paper's co-design ablation is at Base and Large only. "Using the FCMAE framework without modifying the model architecture has a limited impact … the new GRN layer has a rather small effect on performance under the supervised setup", and "the relative improvement is bigger with a larger model". V2-B FCMAE gains +0.8 over V1-B supervised; V2-L gains +1.3 ([ar5iv 2301.00808](https://ar5iv.labs.arxiv.org/html/2301.00808), Table 3).
- **Transfer**: the COCO and ADE20K comparisons are at B/L/H vs **V1 IN-1k** supervised. For example, ADE20K V1-B 49.9 vs V2-B FCMAE 52.1 mIoU (Tables 6–7). There is no V1-in22k vs V2 transfer comparison at Tiny.
- **Cost**: at identical GMACs, V2-T is **1.9× slower at inference and 2.3× slower to train** than V1-T on our A5000 (936 vs 1 743 /s; 245 vs 567 /s training, §4). The timm 4090 benchmark shows the same gap (731 vs 1 647 /s at 384; [benchmark-infer-amp-nchw-pt291-cu128-4090.csv](https://github.com/huggingface/pytorch-image-models/blob/v1.0.26/results/benchmark-infer-amp-nchw-pt291-cu128-4090.csv)). The extra cost is GRN, which takes an L2 norm over the spatial dimensions at every block ([timm `layers/grn.py`](https://github.com/huggingface/pytorch-image-models/blob/v1.0.26/timm/layers/grn.py)). fp16 is safe: under CUDA autocast that `norm` returns float32, which was checked on this machine.
- **Medical or small-data evidence**: none found. The medical benchmarks read for this note (listed in the Summary) test V1 ConvNeXt, DINOv2/v3, EVA-02 and others, but not V2.

**Is the licence usable?**

- The weights are **CC-BY-NC-4.0**. The repo LICENSE is MIT for code and then carries the full "Attribution-NonCommercial 4.0 International" text ([LICENSE](https://github.com/facebookresearch/ConvNeXt-V2/blob/main/LICENSE)). The README says models "are licensed under a CC-BY-NC". The timm HF cards say `license: cc-by-nc-4.0` (HF API tag `license:cc-by-nc-4.0`, not gated).
- The rules (`docs/competition/rules.md` §5) exempt "pretrained models with an incompatible license" from the winner's open-source grant, and the winner licence is itself CC-BY-NC 4.0. So the rules seem to tolerate NC weights. Whether competing for prize money counts as "commercial" use under CC-BY-NC, given the §3.14 warranty that a Submission infringes no third-party rights, is a legal question. The forum thread "Are CC-BY-NC pretrained weights compatible with the winners open-licence obligation?" exists but is unread (`models.md` §2.5).
- **[opinion]** Usable with some legal risk, but not worth it: it is slower, not better at Tiny, and the licence is worse.

### 3.4 DINOv3 ConvNeXt and ViT, and EUPE

- **Tags** (all in 1.0.26): `convnext_{tiny,small,base,large}.dinov3_lvd1689m`; `vit_{small,small_plus,base,large,huge_plus,7b}_patch16_dinov3[_qkvb].lvd1689m`. They are feature models (`num_classes=0`), so there is no ImageNet top-1 row.
- **Frozen quality** ([paper Table 15](https://arxiv.org/html/2508.10104v1)), DINOv3 vs supervised IN-22k ConvNeXt-T, both at 256:

  | Model | IN-ReaL | IN-R | ObjectNet | ADE20k mIoU | NYU depth (lower is better) |
  |---|---|---|---|---|---|
  | DINOv3 ConvNeXt-T | 86.6 | 73.7 | 52.6 | 42.7 | 0.448 |
  | Supervised IN-22k ConvNeXt-T | 87.3 | 45.0 | 44.5 | 24.8 | 0.666 |

  (The T and S DINOv3 rows print identical IN-R and ObjectNet figures, 73.7 and 52.6, which may be a typo in the paper.) The paper trains its models at 256. **[opinion]** The dense-task gain is the relevant part: our Findings are small, local structures (meniscus tears, contusions), which fits the chest X-ray result that DINOv3 gains were "greatest for small focal and boundary-dependent abnormalities" ([2510.07191](https://arxiv.org/abs/2510.07191)).
- **Caveats**:
  - The chest X-ray paper found no consistent DINOv3 > DINOv2 advantage at 224², and "synthetic label corruption showed that this benefit should not be interpreted simply as superior noise robustness".
  - MIDOG 2025: fully fine-tuned DINOv3-ConvNeXt-T overfit to the training domain more than a LoRA-tuned DINOv3-H+ ([2508.21041](https://arxiv.org/abs/2508.21041)). **[opinion]** That argues for a lower backbone learning rate or layer-wise decay when fine-tuning it.
  - The input normalisation differs: check the timm `pretrained_cfg` mean/std.
- **Licence**: timm cfg `dinov3-license`. [DINOv3 LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md): redistribution requires "a copy of this Agreement", compliance with trade controls, and no ITAR or military end uses. It is not OSI. HF API: `timm/convnext_tiny.dinov3_lvd1689m` is `gated: False`; `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` is `gated: "manual"`. **[opinion]** "Publicly available … at no cost" under §6 is satisfied by the ungated timm copy. §5 exempts the weights from the open-source grant. Load them through timm (Apache-2.0 code), as `models.md` §3.4 already says. The host's ruling on the DINOv3 licence thread is still unread.
- **EUPE ConvNeXt** (`convnext_*.eupe_lvd1689m`, timm ≥ 1.0.28): `fair-noncommercial-research-license`. Skip.

### 3.5 EfficientNetV2 and the BatchNorm mobile families (MobileNetV4, RepViT, FastViT, NextViT)

- `tf_efficientnetv2_s.in21k_ft_in1k` stays the strongest *different* ConvNet. It has IN-21k pretraining, Apache-2.0 weights, is in 1.0.26, and has two medical Kaggle wins (lumbar 1st, RSNA 2023 1st). It is cheap: 2.85 GMACs at 224.
- On the A5000, EfficientNetV2-S is 36 % faster in bf16 than in fp16 (2 141 vs 1 364 /s), which suggests its fp16 depthwise kernels are less tuned. T4 fp16 speed: **UNVERIFIED**. Measure it (`models.md` Open question 2).
- **BatchNorm**: a batch here is 2–4 Studies × ~5 Series × 24 Slices, so 240–480 Slices per GPU. That is plenty for BatchNorm statistics **[opinion]**. The caveat is that all Slices in a batch come from 2–4 patients. SyncBN or frozen BN are ablations.
- MobileNetV4 (Apache-2.0, timm-trained IN-12k variants), RepViT (Apache-2.0) and NextViT (Apache-2.0, a TensorRT-oriented hybrid) are fine technically but have no transfer evidence. FastViT weights are under **Apple's custom licences** (`fastvit-license`; MobileCLIP variants `apple-amlr`). Skip FastViT on licence alone.
- **[opinion]** For the efficiency track, `mobilenetv4_conv_aa_large` or `efficientnet_b0` are the candidates to try. Not for accuracy.

### 3.6 Transformers: EVA-02, SigLIP 2, DINOv2/v3 ViT, Hiera, and MetaFormer hybrids

- **EVA-02** (MIT). `eva02_small_patch14_336.mim_in22k_ft_in1k` has the best top-1 in the table (85.77 at 336). Patch 14 does not divide 256 (grid 18×18 drops 4 px), so use 252 or 266 **[opinion]**. MedMNIST+ found fine-tuned ViT-B variants, including EVA-02, "consistently" below CNNs end to end ([2404.15786](https://arxiv.org/abs/2404.15786)). The lumbar 1st place listed "vision transformers" as not working (`models.md` §2.1).
- **SigLIP 2** (Apache-2.0; `vit_*_siglip_*.v2_webli`, and `naflexvit_*` for variable size). Language-supervised web-image towers; the smallest is ViT-B at 23 GMACs at 256. No medical fine-tuning evidence found. **[opinion]** Skip.
- **Hiera** (`hiera_small_abswin_256.sbb2_e200_in12k_ft_in1k`, Apache-2.0, 84.91 at 256). Native 256 through absolute window position embeddings. It failed at 384 unless the table is resized. The original MAE Hiera weights are CC-BY-NC-4.0. No transfer evidence found.
- **CAFormer-S18 / ConvFormer-S18** (Apache-2.0, IN-22k): the only transformer-flavoured family with two lumbar top-5 appearances (4th, 5th). They are ~2× slower than ConvNeXt-T per GMAC on the A5000 (893 vs 1 743 /s). **[opinion]** The best "non-ConvNeXt, non-EfficientNet" diversity pick with a clean licence.
- **CoaT-Lite-Medium** (Apache-2.0, IN-1k): RSNA 2023 1st place's best single model at 384² with a GRU. It needs a fixed `img_size`. **[opinion]** A reasonable alternative to CAFormer, with a direct RSNA medical win.
- **T4**: SDPA-based attention (all timm ViTs) cannot use FlashAttention on sm75 and falls back to torch's memory-efficient or math kernels (**UNVERIFIED** on the Kaggle T4; measure).

### 3.7 MambaOut, RDNet, MaxxViT

- **MambaOut** (Apache-2.0, pure PyTorch gated-CNN blocks, no SSM kernel): 82.74 % (Tiny, IN-1k). It works at any size and is 959 /s vs ConvNeXt-T's 1 743 on the A5000. No IN-22k weights at Tiny and no transfer evidence. Skip.
- **RDNet-T** and **MaxxViTv2-nano** (Apache-2.0) appear in lumbar 4th place's ensemble. They are fine as late diversity members, not first choices.

### 3.8 Excluded: compiled CUDA or not in timm

- **InternImage** (MIT, [LICENSE](https://github.com/OpenGVLab/InternImage/blob/master/LICENSE)): "InternImage employs DCNv3 as its core operator". The "Compiling-free `.whl` package of DCNv3" exists only for cu113/cu116 with torch 1.11–1.12 ([releases](https://github.com/OpenGVLab/InternImage/releases/tag/whl_files)). **FLAG**: it would need a source build for torch 2.10 cu128 on both sides. Not in timm. Excluded.
- **TransNeXt** (Apache-2.0 repo, [README](https://github.com/DaiShiResearch/TransNeXt)): "Release of model code and CUDA implementation for acceleration". The CUDA extension `swattention_extension` is built with `pip install .` against the local nvcc. **FLAG**: compiled extension (the pure-PyTorch path is slower). IN-1k weights only, not in timm. Excluded.
- **Vision Mamba / VMamba-style** models need `mamba-ssm` / `causal-conv1d` (sdist only, `models.md` §6). Lumbar 1st: Mamba < bi-LSTM as aggregator. Excluded. timm's EfficientViM (1.0.30) is a plain-PyTorch Mamba-like mobile model, but a mobile one.

## 4. Throughput check on one A5000 (random-init weights, measured 2026-09-25)

Setup: `timm==1.0.26`, torch 2.10.0+cu128, GPU 0, channels_last, `cudnn.benchmark=True`, input 256². Inference is batch 128 under autocast. Training is batch 64, bf16 autocast, AdamW, forward + backward + step. This is a relative ranking only. The Ampere A5000 is not the Turing T4, and the T4 has to be measured separately (`models.md` Open question 2). The script is not committed.

| Model | Inference fp16 (/s) | Inference bf16 (/s) | Train bf16 (/s) |
|---|---|---|---|
| convnext_tiny | 1 743 | 1 734 | 567 |
| convnextv2_tiny | 936 | 933 | 245 |
| convnext_small | 1 076 | 1 080 | 342 |
| tf_efficientnetv2_s | 1 364 | 2 141 | 473 |
| caformer_s18 | 893 | 761 | 255 |
| convformer_s18 | 815 | 790 | 258 |
| mambaout_tiny | 959 | 1 122 | 436 |
| nextvit_small | 1 694 | 1 566 | 502 |
| hiera_small_abswin_256 | 1 183 | 1 191 | 372 |
| eva02_small_patch14_336 (img_size=256) | 1 469 | 1 457 | 464 |
| vit_small_patch16_dinov3 | 1 765 | 1 739 | 563 |
| repvit_m2_3 | 949 | 1 167 | 254 |
| fastvit_sa24 | 876 | 956 | 247 |
| mobilenetv4_conv_aa_large | 2 747 | 2 193 | 583 |
| coat_lite_medium (img_size=256), rdnet_tiny, maxxvitv2_nano_rw_256 | not measured (run stalled at 0 % GPU on CoaT and was stopped) | | |

Not measured: `convnextv2_nano`. DINOv3 ConvNeXt-T is architecturally `convnext_tiny`, so it runs at the same speed.

**[opinion]** At ~0.6 M Slice views per epoch and ~570 /s per GPU for ConvNeXt-T (encoder only, 4 GPUs), an epoch is ~4–5 min, close to `models.md` §8's estimate. Anything under half ConvNeXt-T's speed (V2, CAFormer) doubles experiment turnaround. With ~4 weeks left, that matters more than a few tenths of top-1.

## 5. Licences and the competition rules (delta to `models.md` §3.4)

| Licence (timm cfg) | Candidates | Usable? **[opinion]** |
|---|---|---|
| Apache-2.0 / MIT / BSD | ConvNeXt V1 (fb and timm), EfficientNetV2, CAFormer/ConvFormer, MambaOut, NextViT, RepViT, MobileNetV4, Hiera-abswin (timm-trained), SigLIP 2, CoaT, RDNet, MaxxViT; EVA-02 (MIT) | Clean. |
| CC-BY-NC-4.0 | **ConvNeXt V2 (all)**, Hiera MAE | Probably allowed by §5 (the winner licence is itself CC-BY-NC). Legal grey zone under §3.14. Avoid. |
| DINOv3 License (custom, not OSI) | DINOv3 ConvNeXt/ViT | Weights exempt under §5, and the ungated timm copy meets §6 "publicly available". Load through timm code. Needs the host's forum ruling. |
| FAIR non-commercial research | EUPE ConvNeXt/ViT (timm ≥ 1.0.28) | Avoid. |
| Apple custom (`fastvit-license`, `apple-amlr`, `apple-ascl`) | FastViT, MobileCLIP-FastViT, AIMv2 | Avoid. |

## 6. Verdict [opinion]

1. **Milestone 5 baseline: keep ConvNeXt-T.** Nothing released in 2023–2026 has shown a clear fine-tuning gain at 20–50 M parameters on small medical data. ConvNeXt-T is the fastest per GMAC of everything measured, and it has the most prior art (lumbar, BoB, chest X-ray ConvNeXt > ViT). Add one ablation: `convnext_tiny.in12k_ft_in1k` vs `convnext_tiny.fb_in22k_ft_in1k`, with 2 seeds each. It is free and resolution-robust.
2. **ConvNeXt V2: no.** It is not better than V1 at Tiny (it is beaten by timm's V1-in12k on ImageNet), about 2× slower to train and run, has no medical evidence, and its weights are CC-BY-NC-4.0.
3. **Milestone 7 ensemble diversity, ranked:**
   1. **`tf_efficientnetv2_s.in21k_ft_in1k`** (Apache-2.0). Different architecture family (BatchNorm, MBConv), two RSNA/medical wins, cheap. This matches `models.md` §8.
   2. **`convnext_tiny.dinov3_lvd1689m`** (DINOv3 License, ungated in timm). Diversity comes from the pretraining, not the architecture. It reuses the baseline code unchanged and is the most promising pretraining for focal Findings at 384². Needs a lower encoder learning rate and the host's licence OK. **If the licence is ruled out, use `caformer_s18.sail_in22k_ft_in1k`** (Apache-2.0, lumbar 4th/5th) or **`coat_lite_medium`** (Apache-2.0, RSNA 2023 1st) instead.
4. **Do not bump timm.** Nothing that needs ≥ 1.0.27 is worth it.
5. **Skip**: EVA-02, SigLIP 2, Hiera (ViT-style, weaker small-data fine-tuning evidence), MambaOut (IN-1k only), FastViT/AIMv2/EUPE (licences), InternImage/TransNeXt/Vim (CUDA extensions).

## Open questions

1. **Checkpoint A/B**: does `convnext_tiny.in12k_ft_in1k` beat `fb_in22k_ft_in1k` on Derived-Label CV at 256 and at 384? Run with 2 seeds.
2. **DINOv3 licence**: the host's ruling (forum thread unread, `models.md` §2.5). Also whether the timm copy of the weights must ship with the DINOv3 Agreement text inside our Kaggle dataset. The licence says redistribution needs "a copy of this Agreement".
3. **T4 fp16 throughput** of ConvNeXt-T, EfficientNetV2-S, DINOv3 ConvNeXt-T and CAFormer-S18 at 256/384. The A5000 ranking above may not carry over, especially depthwise-conv and attention kernels on sm75.
4. **DINOv3 fine-tuning recipe**: encoder learning rate, layer decay, whether to freeze the stem. The MIDOG result suggests it overfits faster when fully fine-tuned.
5. **Kaggle write-ups not read**: RSNA 2025 Intracranial Aneurysm (winners listed by [RSNA](https://www.rsna.org/news/2025/november/2025-ai-challenge-winners); the 7th-place MIC-DKFZ solution is a 3D nnU-Net ResEnc-M, [repo](https://github.com/MIC-DKFZ/kaggle-rsna-intracranial-aneurysm-detection-2025-solution)). Their 2D backbones, and other 2024–2026 medical Kaggle winners, are **UNVERIFIED**. Someone with Kaggle read permission should check them.
6. **EUPE ConvNeXt weights in timm 1.0.26**: would they load into `convnext_tiny` without the 1.0.28 filter? Moot while the licence is non-commercial.
