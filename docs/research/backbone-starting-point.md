# Research: the best starting backbone, and whether ConvNeXt V2 was rejected too fast

Date: 2026-10-02. Scope: re-examine the Slice-encoder choice in `docs/research/models.md` §8 and `docs/research/backbones.md` (both untracked drafts) for milestone 5, with ~3 weeks of training left. In particular: is "ConvNeXt V2 is not worth it here" (backbones.md Summary, §3.3, §6.2) a finding or an absence of evidence; which newer or medical-domain models have real results or real potential for 2.5D knee MRI at 256–384 px with ~4 400 Studies and noisy Derived Labels; and what this competition's own forum and recent Kaggle medical winners actually show. This note adds to and corrects the two earlier notes and does not repeat what they establish (cited by section). Primary sources only: papers (arXiv, PubMed), official repositories and LICENSE files, Hugging Face model cards and the HF API, timm 1.0.26 source and its results CSVs at tag `v1.0.26`, Kaggle winners' own write-ups and repositories, and this competition's forum posts by their authors. Kaggle pages were read as text through the `r.jina.ai` reader, because kaggle.com renders client-side; forum posts are first-hand reports by participants, unreviewed and mostly single-seed, so they are cited as such. Anything without a primary source is marked **UNVERIFIED**; my own judgements are marked **[opinion]**. No weights were downloaded and nothing was installed or trained. Throughput numbers were measured on this machine with random-init models in the installed `timm==1.0.26`, torch 2.10 cu128 (§4).

## Summary

- **Verdict, milestone 5 starting backbone [opinion]: `convnext_tiny.in12k_ft_in1k` (Apache-2.0, timm 1.0.26), run under `torch.compile`.** Not because ConvNeXt V1 is proven best, but because this competition's own evidence says the backbone is not the binding constraint (§2), so the right start is the fastest, most resolution-stable, licence-free checkpoint that every alternative checkpoint can be swapped into with one config string. Compared with the `fb_in22k_ft_in1k` checkpoint named in `models.md` §8 it is +1.3 top-1 at 224, does not collapse at 288 (84.45 vs 78.95), and is +1.05 with the 384 checkpoints (85.15 vs 84.10). Make `convnextv2_tiny.fcmae_ft_in22k_in1k` and `convnext_tiny.dinov3_lvd1689m` the two checkpoint A/B arms of milestone 5 (same code path, 2 seeds each).
- **Ranked shortlist for milestone 7 ensembling [opinion]:**
  1. **CoAtNet, `coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`** (or `coatnet_2_rw_224.sw_in12k_ft_in1k` if time allows; Apache-2.0, timm 1.0.26). It is the only family with several independent first-hand reports of ≥ 0.93 public LB *single-fold* in this competition (2.5D CoAtNet at 224–384, §2.1), and it is a conv+attention hybrid, so it decorrelates from ConvNeXt.
  2. **DINOv2 ViT-S/14, `vit_small_patch14_dinov2.lvd142m`** (Apache-2.0). The most-used encoder in this competition's public pipelines, including the 0.940–0.943 public ensembles; self-supervised ViT, so the most different pretraining and architecture from the baseline. Small ≈ Base here (controlled: +0.0011 vs a 0.0020 noise floor).
  3. **`tf_efficientnetv2_s.in21k_ft_in1k`** (Apache-2.0), unchanged from `backbones.md` §6.3: cheap, BatchNorm/MBConv, used by RSNA 2023 1st, lumbar 1st/3rd and RSNA 2025 aneurysm 9th place.
  A fourth, high-potential/low-evidence option is **OrthoFoundation** (knee-MRI DINOv3 ViT-L, weights released, §3.6) as a frozen-feature member.
- **ConvNeXt V2: the "not worth it" claim is weakened; its conclusion survives only for a different reason than the one given.** Of its four arguments: (1) **speed is mostly wrong** — the 2× gap is an eager-mode artefact; with `torch.compile` V2-T is 1.12× slower at inference and 1.24× slower to train than V1-T on our A5000, and V2-T compiled trains faster than V1-T eager (§4); (2) **the licence argument is weak** — the competition's own winner licence is CC-BY-NC 4.0, the rules exempt incompatible pretrained weights, and the host has ruled that prize money does not make non-commercial use commercial (§5); (3) **"not better at Tiny" is untested, not tested-and-negative** — the like-for-like IN-1k comparison gives V2 +0.8 to +1.1 top-1 at every size from Atto to Base (the paper's "bigger with a larger model" refers to the co-design ablation at Base/Large), V2-T loses only to timm's *differently trained* V1-T `in12k` checkpoint, and V2-T is ahead of it on all three robustness sets at 224 (§3.1); (4) "no medical evidence" is true, but neither is there for `convnext_tiny.in12k_ft_in1k`. What survives: no source shows V2 beating V1 on a medical or small-data task, there is one first-hand report of fp16 NaNs with V2 (RSNA 2025 aneurysm 9th place), and on the Kaggle T4 Triton is not supported, so inference runs eagerly at ~half speed. Given that backbone swaps in this competition have so far measured at or below the noise floor, **V2 deserves a milestone-5 A/B arm, not rejection, and not promotion to the baseline.**
- **This competition's evidence (§2) changes the frame more than any paper does.** Controlled DINOv2-S → B: +0.0011 macro AUC against a measured seed noise floor of 0.0020. A five-fold ResNet at 224 px reports 0.954 public LB, a single-fold 2.5D CoAtNet at 224 px 0.950, against a leaderboard top of ~0.958. Every first-hand account of moving from ~0.87 to 0.93+ credits better report labels, not the backbone. **[opinion]** The milestone-5 decision that matters is throughput, so that seeds, folds and label variants can be iterated, not which 28 M-parameter ImageNet backbone is used.
- **Corrections to the earlier notes** (details in place, list in §7): V2 speed (backbones.md §3.3, §4); V2 licence risk (backbones.md §3.3, §5); OrthoFoundation weights *are* released (models.md §3.3, Open question 8); RadImageNet has knee-MRI evidence, though mixed (models.md §3.3); RAD-DINO is MIT; bf16 on the T4 is emulated, not just risky (models.md §1); DINOv3's advantage is reported at 512 px, not at 224–256 (backbones.md §3.4); the forum is readable and answers several open questions (models.md §2.5).

## 1. What would make a backbone "better" here

From `models.md` §1, §5 and `backbones.md` §1, plus what this note adds:

- **The noise floor decides what is measurable.** A controlled post in this competition measured a seed-to-seed noise floor of 0.0020 macro AUC on 3-fold Derived-Label OOF over 2 652 Studies ([discussion 735154](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735154)). The 58 Labelled Studies have per-Finding standard errors of 0.04–0.09 (same post; `models.md` §5 computes ≈ 0.09 for MCL). A backbone that is "better" by less than ~0.002 is invisible to us. ImageNet top-1 differences of ~1 point between ConvNeXt checkpoints are not expected to map to differences larger than that **[opinion]**.
- **Budget, in wall-clock terms.** ~585 k Slice views per epoch (24 371 Series × 24 Slices). At the compiled training rates in §4, one epoch on 4 GPUs takes ~3.1 min for ConvNeXt-T and ~3.9 min for V2-T (encoder only, before gradient checkpointing and data loading; **[opinion]** arithmetic, not measured end to end). Ten epochs × 5 folds is ~2.6 h vs ~3.2 h wall-clock. Over ~3 weeks (~500 wall-clock hours on the 4-GPU box) this is a 20 % throughput difference, not a decisive one. In eager mode it is 2.3× (~7.3 h), which would be decisive for ablation turnaround.
- **Inference does not bind the choice.** `models.md` §7: the GPU part of one 5-fold ConvNeXt-T pass is minutes. The forum confirms an end-to-end 9 h budget is comfortable when nothing silly happens (§2.3).
- **Resolution.** Our Cache v1 is 256². This competition's strong reports are at 224–384 (§2.1), and a resolution step 224 → 336 measured −0.005 public LB in one pipeline ([dudghks5893 README, Exp. 40](https://github.com/dudghks5893/RSNA-Knee-Abnormality-Detection)). Evidence that favours a backbone *only* at 512 (DINOv3 on chest X-rays) does not transfer to us.

## 2. What this competition's forum and repositories show

Read on 2026-10-02 via `r.jina.ai`. All numbers are the posters' own; most are single-seed and public-LB. "Public LB" is ~1 300-Study macro AUC on the public share of the hidden test.

### 2.1 Backbones that score

| Report (author, link) | Backbone, input | Score | Controlled? |
|---|---|---|---|
| [735304](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735304), CoolinLai (14th) | "A five-fold ResNet with a resolution of 224px" | 0.954 public LB | No ablation given |
| 735304, another participant | "2.5D CoAtNet at 224 (a few neighbouring slices at a time)", single fold | 0.950 public LB; "Bigger models weren't helping either, so I figured the labels were the bottleneck" | No |
| 735304, another participant | "full train CoAtNet with 288*288", then label work | 0.938 → 0.949 public LB, "still label" | No |
| 735304, another participant | "Single fold, CoAtNet, 384*384" | 0.937 | No |
| 735304, Quan Vu (15th) | Qwen 3.5 2B VLM fine-tuned, 384² | 0.950 single fold, ~3.5 h | No |
| [740610](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/740610) | 3× DINOv2-S/14 at 336 + `coatnet_rmlp_2_rw_384` at 384, 20 checkpoints | 0.903 | Ablations of other factors; "Earlier DINOv3-B trials … unsuccessful under an older pipeline" (not a controlled comparison) |
| [NTejas-1 README](https://github.com/NTejas-1/RSNA-Knee-Abnormality-Detection) | Public 0.940 ensemble = DINOv2-S arms + RadImageNet ResNet50 arms + CoAtNet arm | 0.940–0.941 public LB; "the leaderboard leader scored 0.958, with places 2-13 packed between 0.954 and 0.956" | Arm A (RadImageNet ResNet50) vs Arm B (ImageNet ResNet50), same code, different seed, 224 px: Gold-58 OOF 0.8955 vs 0.8892; 50/50 rank blend 0.9078 (rank correlation 0.756) |
| [740162](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/740162), reply | — | "DinoV3 doesn't perform as good as DinoV2 for me" | No |
| [bishnoiyash HF blog](https://huggingface.co/blog/bishnoiyash/rsna-competetion) | `efficientnet_b3`, 288² | 0.903 (rank 18 on 2026-08-09) | Proxy-trial HP search; "Plain max-pooling outperformed … gated-attention pooling" |
| [740164](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/740164), reply | "Resnet34 … mundane linear head", public LLM labels | 0.910 | No |

### 2.2 The one controlled backbone experiment

[735154](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735154) ("Scaling the encoder bought us nothing (+0.0011)"): identical data, seed, folds and batch; DINOv2-Small → DINOv2-Base (22 M → 87 M, 3.9× the compute per step) "moved our CV by **+0.0011** against a measured noise floor of **0.0020**. A null." Only 5 of 12 Findings improved. The same post shows how easily a backbone comparison is corrupted: RAD-DINO lost at first because the model hard-coded ImageNet mean/std while RAD-DINO expects greyscale 0.5307/0.2583 — "a checkpoint carries its own preprocessing contract". A second pipeline found DINOv2 S → B +0.009 and B → L −0.014 public LB, single fold ([dudghks5893 README](https://github.com/dudghks5893/RSNA-Knee-Abnormality-Detection), Exp. 37 and the Large run).

**[opinion]** Relevant to us in two ways: (a) a backbone A/B needs ≥ 2 seeds and per-checkpoint normalisation from `pretrained_cfg`; (b) larger encoders are not where the score is.

### 2.3 Other facts from the forum that bear on the backbone

- **bf16 on the T4 is emulated, not just imprecise.** "T4 and P100 have no bf16 units. PyTorch doesn't error: it emulates, and each forward pass got ~50x slower" — a time guard then wrote 0.5 for half the test and the score fell 0.851 → 0.710 ([744230](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/744230)). A reply adds that `torch.cuda.is_bf16_supported()` may need `including_emulation=False`. This sharpens `models.md` §1 ("validate fp16 inference"): inference must autocast to fp16, and the fp16 numerics of each backbone must be checked on OOF before submission.
- **CoAtNet on the T4 for *training* was 2.57 s/step vs ResNet50's 0.30 s/step** ([NTejas-1 README](https://github.com/NTejas-1/RSNA-Knee-Abnormality-Detection), "CoAtNet was abandoned on T4 hardware"). We train on A5000s, so this matters only for T4 inference time (§4).
- **Licence rulings** are in §5.

### 2.4 Recent Kaggle medical winners (adds to `models.md` §2 and `backbones.md` Summary)

| Competition, place | 2D/3D, backbone | Source |
|---|---|---|
| RSNA 2025 Intracranial Aneurysm, 1st | 3D: nnU-Net ResEnc-M vessel segmentation, its truncated encoder reused for ROI classification | [repo configs](https://github.com/uchiyama33/rsna2025_1st_place) |
| RSNA 2025 Aneurysm, 2nd | 3D nnU-Net ResEnc with classification heads | [repo](https://github.com/PengchengShi1220/RSNA2025_Intracranial-Aneurysm-Detection) |
| RSNA 2025 Aneurysm, 7th | 3D nnU-Net ResEnc-M | [repo](https://github.com/MIC-DKFZ/kaggle-rsna-intracranial-aneurysm-detection-2025-solution) (`backbones.md` Open question 5) |
| RSNA 2025 Aneurysm, 8th | **2.5D `convnext_base.dinov3_lvd1689m`**, 448 crops from 512, 3 neighbouring Slices as RGB, 4 models; stage-2 transformer over Slice features. No backbone ablation published. | [write-up](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/8th-place-solution), [repo `train_stage1.py`](https://github.com/KonradHabel/rsna) |
| RSNA 2025 Aneurysm, 9th | 2.5D YOLO with `tf_efficientnetv2_s.in21k_ft_in1k` backbone; 3D CenterNet with EffNetV2-S extractor. "In the BYU competition, our best-performing backbone was `timm/convnextv2_base.fcmae_ft_in22k_in1k`. However, in the current competition, training with half precision caused the loss to quickly become NaN … We hypothesize that if trained in full precision, this backbone could achieve performance comparable to YOLO11m and `tf_efficientnetv2_s`." | [write-up](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/9th-place-solution), [repo](https://github.com/tom99763/9th-place-solution-RSNA-IAD) |
| MICCAI 2024 CXR-LT, 4th/5th | Ensemble of ConvNeXt V2 and MaxViT pretrained on external CXR; no comparison against other backbones | [arXiv 2410.10710](https://arxiv.org/abs/2410.10710) |
| 2025 competitions overall | "For the first time, Transformer-based architectures outnumbered those based on convolutional neural networks (CNNs) among winning solutions"; DINOv2 named as a commonly used pretrained model | [ML Contests 2025 report](https://mlcontests.com/state-of-machine-learning-competitions-2025/) |

**ConvNeXt V2 in Kaggle medical winners: one first-hand mention (above), as a backbone that did not train stably in fp16.** No top-3 medical Kaggle solution found used it. DINOv3 ConvNeXt: one (aneurysm 8th, 2.5D, the closest analogue to our 2.5D design), without an ablation. DINOv2: widespread in this competition's public pipelines.

## 3. Candidates: evidence count, potential, and what the earlier notes got wrong

### 3.1 ConvNeXt V2 (Nano → Base)

**ImageNet, from timm `results-*.csv` @ v1.0.26** (top-1 %, at 224 unless stated; IN-R/Sketch/IN-A are robustness proxies for distribution shift):

| Checkpoint | IN-1k | @288 | @384 ckpt | IN-R | Sketch | IN-A |
|---|---|---|---|---|---|---|
| `convnext_tiny.fb_in22k_ft_in1k` | 82.90 | 78.95 | 84.10 | 50.98 | 38.46 | 36.64 |
| `convnext_tiny.in12k_ft_in1k` | 84.19 | 84.45 | 85.15 | 51.64 | 40.17 | 38.08 |
| `convnextv2_tiny.fcmae_ft_in22k_in1k` | 83.90 | 84.43 | 85.10 | **53.27** | **41.64** | **39.72** |
| `convnext_nano.in12k_ft_in1k` | 82.31 | 82.88 | — | 47.19 | 34.67 | 24.07 |
| `convnextv2_nano.fcmae_ft_in22k_in1k` | 82.04 | 82.67 | 83.37 | 47.87 | 35.50 | 27.15 |
| `convnext_base.fb_in22k_ft_in1k` | 85.81 | 86.30 | — | 61.78 | 48.80 | 54.77 |
| `convnextv2_base.fcmae_ft_in22k_in1k` | **86.75** | **86.99** | 87.64 | **64.61** | **50.56** | **60.52** |

(At 288 the IN-A ordering at Tiny flips: V1-in12k 47.53 vs V2 41.76.)

**Like-for-like (same IN-1k data, V1 supervised vs V2 FCMAE)**, from the paper ([ar5iv 2301.00808](https://ar5iv.labs.arxiv.org/html/2301.00808), Fig./Table on model scaling): Atto 75.7 → 76.7, Femto 77.5 → 78.5, Pico 79.5 → 80.3, Nano 80.8 → 81.9, Tiny 82.1 → 83.0, Base 83.8 → 84.9, Large 84.3 → 85.8. The gain is +0.8 to +1.1 from Atto to Base and +1.5 at Large.

What this means:

- **Correction to `backbones.md` §3.3.** The quoted "the relative improvement is bigger with a larger model" is real but comes from the co-design ablation at Base/Large. The size-scaling comparison shows the FCMAE+GRN gain is roughly constant (~+1 point) down to Atto. "Tiny not better" holds only against timm's `in12k_ft_in1k` checkpoint, which is a different and stronger *training recipe* on a different dataset (IN-12k), not a V1 vs V2 architecture comparison. Against the Facebook V1 checkpoint the earlier notes actually recommended, V2-T is +1.0 at 224, +5.5 at 288, +1.0 at 384, and +2.3 IN-R.
- **Robustness**: at 224, V2-T beats V1-T-in12k on IN-R (+1.6), Sketch (+1.5) and IN-A (+1.6). These are the closest public proxies we have for "transfers to a grey-scale non-photo domain", and they are small.
- **At Base**, V2 is clearly ahead of V1-fb-in22k (+0.9 top-1, +2.8 IN-R, +5.8 IN-A). This is "tested elsewhere and better", but Base is 3.5× the compute of Tiny, and this competition's scaling evidence (§2.2) is null.
- **At Nano**, V2 brings nothing over timm's V1-Nano-in12k on top-1 and +0.7/+0.8/+3.1 on the robustness sets.
- **Medical/small-data evidence for V2: none controlled.** Uses only: CXR-LT 2024 4th/5th (no backbone comparison), MIDOG 2025 track 2 ([arXiv 2508.18831](https://arxiv.org/abs/2508.18831), V2-Base, no comparison found), and the aneurysm-9th "best in BYU, NaN in fp16" remark. For comparison, the earlier notes' recommended V1 checkpoints also have no controlled medical evidence *for those checkpoints*; the V1 family's evidence is lumbar placings (`models.md` §2.1).
- **The FCMAE-only checkpoints** (`convnextv2_*.fcmae`, no label fine-tune, CC-BY-NC) are the "potential" argument: masked-image pretraining without label bias. No evidence found that they transfer better to MRI than the supervised fine-tuned versions; the MAE literature says such features need full fine-tuning, which we do. **[opinion]** Not worth a separate arm.
- **fp16**: one first-hand report of NaNs with V2-Base in fp16 training (aneurysm 9th, above, attributed by the authors to "ConvNeXt architectures" generally). We train in bf16, so the training risk is low; T4 inference must be fp16 (§2.3), so V2's fp16 OOF must be checked against fp32 before any submission. `backbones.md` §3.3 already verified that GRN's `norm` returns float32 under autocast.

**Evidence count for V2 at our sizes: tested-and-better on ImageNet and robustness proxies vs the Facebook V1 checkpoint; tested-and-equal-or-slightly-worse on IN-1k top-1 vs timm V1-in12k; untested on any medical or small-data task.** The earlier note presented the last item and the speed as a negative result. It is an absence of evidence.

### 3.2 ConvNeXt V1 checkpoint (adds to `backbones.md` §3.2)

`convnext_tiny.in12k_ft_in1k` is the strongest Tiny V1 checkpoint on IN-1k at 224 and 288 and equal at 384 (table above), Apache-2.0, and the fastest model per GMAC we measured. `backbones.md` proposed it as an A/B against `fb_in22k_ft_in1k`; **[opinion]** make it the default instead, because the fb checkpoint's 288 collapse (78.95) is a resolution-fragility signal and there is nothing on the other side of the scale. Keep `fb_in22k_ft_in1k` out of the A/B list; spend those runs on V2 and DINOv3.

### 3.3 DINOv3 ConvNeXt-T/S and ViT-S/B (adds to `backbones.md` §3.4)

- **Evidence, counted:** chest X-ray, 816 183 radiographs, full fine-tuning of ConvNeXt-B and ViT-B/16: "DINOv3 did not consistently outperform DINOv2 at 224 x 224 pixels, but became the strongest initialization at 512 x 512, especially with ConvNeXt-B" ([arXiv 2510.07191](https://arxiv.org/abs/2510.07191)); "no significant benefit from DINOv3, higher resolution, or backbone choice" in the paediatric cohort. RSNA 2025 aneurysm 8th place used 2.5D DINOv3 ConvNeXt-B at 448 without an ablation (§2.4). MIDOG 2025 (`backbones.md` §3.4) is not a comparison against supervised ConvNeXt. In this competition: two uncontrolled negative anecdotes (DINOv3 < DINOv2; DINOv3-B "unsuccessful", §2.1). OrthoFoundation's authors chose DINOv3-L as the best starting point for knee-ACL transfer by five transferability estimators (§3.6).
- **Correction to `backbones.md` §3.4/§6.3.2** ("the most promising pretraining for focal Findings at 384²"): the cited chest X-ray evidence is for 512², and at 224² it is a tie with DINOv2. At our 256² the evidence is neutral. It remains the cheapest pretraining-diversity arm (same architecture, same speed as the baseline), so it stays an A/B arm, but it is not the expected winner **[opinion]**.
- `vit_small_patch16_dinov3.lvd1689m`: no medical fine-tuning evidence beyond the frozen benchmark already cited in `backbones.md` §3.1. DINOv2-S has more evidence in this competition (§2). **[opinion]** Prefer DINOv2-S as the ViT ensemble member (Apache-2.0, competition-proven), DINOv3 ViT-S only if DINOv3 ConvNeXt wins its A/B.

### 3.4 CoAtNet and MaxViT (only grazed in the earlier notes)

- **CoAtNet** (`coatnet_*_rw_224.sw_in12k_ft_in1k`, Apache-2.0, timm 1.0.26; IN-1k 84.94 for `rmlp_1_rw2` at 41 M params, 86.58 for `2_rw` at 73 M). This competition: four independent first-hand reports of 0.937–0.950 public LB single-fold at 224/288/384 (§2.1) and a CoAtNet arm in the public 0.940 ensemble. No paper evidence in medical imaging found. The reports all credit labels rather than the backbone, so this is "tested here and works", not "tested and better than ConvNeXt" **[opinion]**. Costs: fixed `img_size` at creation (timm `maxxvit.py` window/rel-pos tables), attention on the T4 without FlashAttention, slower per GMAC (§4). It is the strongest *diversity* candidate because it is the one family the top of this leaderboard is known to use.
- **MaxViT/MaxxViT**: lumbar 3rd/4th (`models.md` §2.1). No knee evidence. Same fixed-size cost. Skip in favour of CoAtNet.

### 3.5 Other generic families (deltas only)

- **EVA-02, SigLIP 2, Hiera, MambaOut, CAFormer/ConvFormer, MobileNetV4, RepViT, FastViT**: no new medical or competition evidence beyond `backbones.md` §3.5–3.7. Licences in timm cfg: EVA-02 MIT; SigLIP 2 and PE-Core (`vit_pe_core_{tiny,small}_patch16_384.fb`, not covered before) Apache-2.0; Hiera `abswin` Apache-2.0 but MAE Hiera CC-BY-NC; AIMv2 `apple-ascl`. **[opinion]** Unchanged: skip for milestone 5–7; none has a reason to displace CoAtNet/DINOv2/EffNetV2 as diversity members.
- **EfficientNetV2-S**: one more medical Kaggle use (aneurysm 9th, §2.4). Note that `torch.compile` made its training *slower* on the A5000 (§4); train it eagerly in bf16.

### 3.6 Medical- and MRI-pretrained weights (corrects `models.md` §3.3)

| Weights | What | Licence / access | Evidence for us | Fit **[opinion]** |
|---|---|---|---|---|
| **OrthoFoundation-L** ([repo](https://github.com/ytrsk/OrthoFoundation)); also **OrthoFoundation-MSK-5M** ([repo](https://github.com/ytrsk/OrthoFoundation-MSK-5M)) | ViT-L/16 initialised from DINOv3-L, continued DINO self-supervision on 1 251 655 knee images incl. **893 985 knee MRI slices** (OAI, fastMRI, private); MSK-5M: ~5 M MSK images | Repo **MIT**; checkpoint **released** via Git LFS (`OrthoFoudation-L.pth`, 1 213 056 638 bytes). Derived from DINOv3 weights and OAI/fastMRI data, so the DINOv3 Licence and the data-use terms plausibly carry over (**UNVERIFIED**, legal). Code loads through the DINOv3 torch-hub repo. Loading into timm `vit_large_patch16_dinov3` needs a key remap (**UNVERIFIED**). | Authors' full fine-tuning: ACL AUROC 98.49, MCL 93.34, cartilage 93.38, meniscus accuracy 84.74; ACL 94.39 with 12.5 % labels. Baseline comparisons are in the paper figures, which I could not extract (**UNVERIFIED**). | **Correction**: `models.md` §3.3 and Open question 8 say the weights are unconfirmed; they are public. Highest *domain* potential of anything found. ViT-L is ~18× ConvNeXt-T's compute per Slice **[opinion]**, so full fine-tuning is impractical in 3 weeks; a **frozen-feature member** (embed all Slices once, train the existing Series/Study aggregator on cached features) is feasible. Milestone-7 stretch. |
| **OrthoDiffusion** ([arXiv 2602.20752](https://arxiv.org/abs/2602.20752), [repo](https://github.com/lt-0123/OrthoDiffusion), [HF](https://huggingface.co/lanstat0123/orthodiffusion)) | Three plane-specific 3D diffusion U-Nets pretrained on 15 948 unlabeled knee MRI exams (PDW Sag/Cor/Ax), features taken from denoising blocks | MIT (repo and HF); 3 × ~553 MB | Fine-tuned macro AUROC 0.908 over 8 knee abnormalities (ACL, PCL, MM, LM, MCL, LCL, patellar dislocation, effusion) vs 3D-UNet/3D-ResNet-18 from scratch only; input 16 central Slices × 256². No comparison against ImageNet 2D. | On-target labels, weak baselines, a 3D diffusion feature pipeline and fixed 16-Slice PDW input. **[opinion]** Skip: engineering cost too high for 3 weeks. |
| **KneePreM** ([arXiv 2609.31461](https://arxiv.org/abs/2609.31461), 25 Sep 2026) | 3D U-Net MAE on 19 011 OAI knee MRI series | No code or weights found (GitHub search) | fastMRI+ 2-label AUC 0.722 at 50 % data; beats random init and SuPreM | Not available. |
| **MRI-CORE** ([repo](https://github.com/mazurowski-lab/mri_foundation)) | SAM ViT-B image encoder trained on MRI | Google Drive checkpoint; **no LICENSE file** (GitHub API: none) | Segmentation/linear-probe claims | No licence = no grant. Skip. |
| **RadImageNet** ResNet50/DenseNet121 ([repo](https://github.com/BMEII-AI/RadImageNet)) | Supervised on 1.35 M CT/MRI/US key images | Repo MIT; a forum post says the ResNet-50 checkpoint is CC-BY-NC-SA-4.0 ([735121](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735121), **UNVERIFIED**) | Paper: knee MRI "anterior cruciate ligament injuries (MRI), and meniscal tears (MRI) … 4.8%, and 4.5% AUC improvements" over ImageNet ([PubMed 36204533](https://pubmed.ncbi.nlm.nih.gov/36204533/)); a 2025 re-test: "We do not find evidence confirming RadImageNet pre-training to provide superior downstream performance for ACL tear" ([arXiv 2508.17567](https://arxiv.org/abs/2508.17567)); this competition: +0.006 Gold-58 single-seed over ImageNet ResNet50 (§2.1), inside the Gold-58 noise | **Correction** to `models.md` §3.3 ("evidence … is not established"): there is direct knee-MRI evidence, mixed. Only old architectures. **[opinion]** Not a starting point; a cheap diversity member if ResNet50 fits the code path. |
| **RAD-DINO** ([HF card](https://huggingface.co/microsoft/rad-dino)) | DINOv2 ViT-B/14 on chest X-rays | **MIT** (card `license_name: mit`, not gated) | In this competition it lost to DINOv2 until its normalisation was fixed; corrected result not posted (§2.2) | Chest X-ray only. Skip. |
| MedSigLIP ([HF](https://huggingface.co/google/medsiglip-448)) | SigLIP 400M at 448 | `health-ai-developer-foundations` terms, gated | None for knee MRI | Licence and size. Skip. |
| BiomedCLIP, MedicalNet, SAM-Med3D, Models Genesis, SwinUNETR/BrainSegFounder, Pillar-0, Merlin | — | as in `models.md` §3.3 (Merlin: CT) | None for knee MRI | Unchanged: skip. |

## 4. Throughput on one A5000, eager vs `torch.compile` (measured 2026-10-02)

Setup as `backbones.md` §4 (random init, 256², channels_last, inference batch 128 fp16 autocast, training batch 64 bf16 autocast + AdamW step, `cudnn.benchmark`), plus a second column pair with `torch.compile(model)` (default mode, inductor, Triton 3.6.0, which is also in `env/docker/kaggle-runtime.txt`). Slices/s, GPU 0, other GPUs idle. Script not committed (scratchpad).

| Model | Inference eager | Inference compiled | Train eager | Train compiled |
|---|---|---|---|---|
| convnext_nano | 2 314 | 4 654 | 841 | 1 214 |
| convnextv2_nano | 1 369 | 4 152 | 382 | 1 003 |
| **convnext_tiny** | **1 725** | **2 766** | **569** | **785** |
| **convnextv2_tiny** | **935** | **2 463** | **245** | **633** |
| convnext_small | 1 064 | 1 612 | 342 | 456 |
| convnext_base | 764 | 1 104 | 248 | 323 |
| convnextv2_base | 426 | 1 010 | 111 | 275 |
| tf_efficientnetv2_s | 2 017 | 2 705 | 480 | 369 |
| caformer_s18 | 822 | 2 749 | 295 | 684 |
| mambaout_tiny | 1 333 | 2 488 | 463 | 666 |
| hiera_small_abswin_256 | 1 198 | 1 914 | 378 | 590 |
| vit_small_patch16_dinov3 | 1 756 | failed (no C++ compiler, below) | 562 | failed |
| vit_base_patch16_dinov3 | 725 | failed | 240 | failed |
| vit_small_patch14_dinov2 (img_size 252) | 2 240 | 2 968 | 641 | 831 |
| coatnet_rmlp_1_rw2_224 (img_size 256) | 879 | 1 288 | 240 | 284 |
| coatnet_2_rw_224 (img_size 256) | 592 | 847 | 169 | 208 |

`maxvit_tiny_tf_224` was queued but the run hit its time limit before reaching it.

Ratios V1/V2: Tiny inference 1.84× eager → **1.12× compiled**; Tiny training 2.32× → **1.24×**; Base training 2.23× → 1.17×. The GRN cost is unfused element-wise and reduction memory traffic; rewriting GRN in eager (`square().sum().sqrt()` in fp32, or `torch.linalg.vector_norm`) did not help (measured on GPU 1: 604–793 vs 785–793 /s), so the fix is compilation, not a code change.

Caveats:

- **Triton lists "NVIDIA GPUs (Compute Capability 8.0+)" as supported** ([Triton README](https://github.com/triton-lang/triton/blob/main/README.md)); the T4 is sm75. So on Kaggle, plan for **eager** inference and V2-T at roughly half V1-T's speed. With ~173 k sampled Slices per model pass (7 200 Series × 24), even at a third of the A5000's eager rate that is ~10 min per V2-T model per T4 **[opinion, arithmetic; T4 unmeasured]** — irrelevant to the 9 h limit, relevant to the efficiency track.
- **`torch.compile` failed for the DINOv3 ViTs** in our container with `InvalidCxxCompiler: No working C++ compiler found` (the image has `gcc` but no `g++`, which inductor wants for some CPU-side kernels). ConvNeXt V1/V2, CoAtNet, CAFormer, MambaOut, Hiera, EfficientNetV2 and DINOv2 compiled fine. Adding `g++` to the image would be a Dockerfile change (not done). Whether the Kaggle image has `g++`: **UNVERIFIED**.
- CoAtNet is the expensive diversity member: `rmlp_1_rw2` trains at 0.36× ConvNeXt-T's compiled rate, i.e. ~8.6 min per epoch on 4 GPUs, ~7 h for 10 epochs × 5 folds **[opinion, arithmetic]**. Affordable once, not as an ablation vehicle.
- Compilation adds ~1–2 min per process start and recompiles on new shapes; with variable Series counts per Study, the encoder must see a fixed Slice batch shape (pad, or compile with `dynamic=False` on a fixed `B×K` chunk) **[opinion]**.

## 5. Licences against the rules (corrects `backbones.md` §3.3 and §5)

What the rules say (`docs/competition/rules.md`):

- "6. WINNER LICENSE TYPE — **CC-BY-NC 4.0**", and §5: "You hereby license and will license your winning Submission and the source code used to generate the Submission under CC-BY-NC 4.0 …". (The same sentence calls CC-BY-NC "an Open Source Initiative-approved license … that in no event limits commercial use", which CC-BY-NC is not; the clause contradicts itself.)
- §5: "In the event that input data or pretrained models with an incompatible license are used to generate your winning solution, you do not need to grant an open source license in the preceding Section for that data and/or model(s)."
- General Rules "Use of Open Source": open-source **code** must be OSI-licensed and not limit commercial use. Weights are not code here; timm code is Apache-2.0.

What the host has said:

- On non-commercial external resources: "From the competition's perspective, use of these datasets would be considered non-commercial; receipt of competition prize money does not, by itself, make their use a commercial sale or commercial exploitation. These datasets would not be excluded by the competition rules solely because their licenses restrict use to non-commercial purposes." (Po-Hao Chen, Competition Host, [733965](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/733965)). Accessibility (straightforward registration vs institutional approval) is the separate test.
- The direct question about CC-BY-NC(-SA) **pretrained weights** ([735121](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735121)) has 0 replies as of 2026-10-02.

**[opinion]** Consequences:

- **CC-BY-NC weights (ConvNeXt V2, Hiera-MAE) are not a practical blocker.** A model fine-tuned from them can be released under CC-BY-NC 4.0, which is exactly the winner licence; §5 exempts them anyway; and the host's reasoning about prize money applies to weights at least as naturally as to datasets. Residual risk: the host has not ruled on weights specifically. `backbones.md` §5 ("Legal grey zone under §3.14. Avoid.") overstated it.
- **DINOv3 Licence** (ConvNeXt/ViT `*.dinov3_lvd1689m`, OrthoFoundation by derivation): permits commercial use; weights exempt under §5; ship the Agreement text with our Kaggle weights dataset (`backbones.md` Open question 2). Unchanged.
- **FAIR non-commercial research licence (EUPE)**: "research" rather than merely "non-commercial"; still not worth a timm bump (`backbones.md` §2). Unchanged.
- **Weights with no licence (MRI-CORE)**: no grant at all. Avoid.

## 6. Comparison table

Evidence count = independent sources that tested this model (or checkpoint family) on medical imaging or this competition: **T+** tested and better than a reasonable baseline, **T=** tested, no clear difference, **T−** tested and worse, **U** used without a comparison. "A5000 train /s" is §4 (compiled / eager) or `backbones.md` §4 (eager only).

| Model (timm 1.0.26 tag) | Evidence count | Licence | In timm 1.0.26 | A5000 train /s @256 (compiled / eager) | Results vs potential **[opinion]** |
|---|---|---|---|---|---|
| `convnext_tiny.in12k_ft_in1k` | 0 for this checkpoint; V1 family: lumbar 1st/2nd/3rd/5th U, BoB T+ (generic) | Apache-2.0 | yes | 785 / 569 | **Results**: best Tiny V1 on IN-1k at 224–384, resolution-stable, fastest. Potential: ordinary. **Milestone-5 baseline.** |
| `convnextv2_tiny.fcmae_ft_in22k_in1k` (+ `_384`) | 0 medical; 1 Kaggle U (BYU, via aneurysm 9th) with an fp16 NaN report; ImageNet/robustness T+ vs V1-fb, T= vs V1-in12k | CC-BY-NC-4.0 (compatible with the CC-BY-NC winner licence) | yes | 633 / 245 | **Potential > results.** Small but consistent robustness edge; untested on medical data. **Milestone-5 A/B arm.** |
| `convnextv2_nano` / `_base` `.fcmae_ft_in22k_in1k` | 0 / CXR-LT U, MIDOG U | CC-BY-NC-4.0 | yes | 1 003 / 382; 275 / 111 | Nano: efficiency-track candidate only. Base: tested-elsewhere-better on ImageNet, but scaling is null here. Skip. |
| `convnext_tiny.dinov3_lvd1689m` | CXR T= at 224, T+ at 512 (ConvNeXt-B); aneurysm 8th U (ConvNeXt-B, 2.5D); knee forum 2× T− (uncontrolled, DINOv3 generally) | DINOv3 Licence | yes | 785 / 569 (same arch) | **Potential > results** at 256. Free A/B (same code, same speed). **Milestone-5 A/B arm.** |
| `coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k` / `coatnet_2_rw_224.sw_in12k_ft_in1k` | This competition: 4× U at 0.937–0.950 single-fold, in the 0.940 public ensemble | Apache-2.0 | yes (fixed `img_size`) | 284 / 240 (rmlp_1); 208 / 169 (2_rw) | **Results** here, uncontrolled. **Shortlist #1.** |
| `vit_small_patch14_dinov2.lvd142m` | This competition: many U (0.887–0.94 ensembles), 1 controlled T= (S vs B); AnyMC3D/Raptor frozen U (`models.md` §2.4); MedMNIST T+ with tuned LR | Apache-2.0 | yes (patch 14: use 252/266) | 831 / 641 (252²) | **Results** here. **Shortlist #2.** |
| `tf_efficientnetv2_s.in21k_ft_in1k` | RSNA 2023 1st, lumbar 1st/3rd, aneurysm 9th U | Apache-2.0 | yes | 369 / 480 | **Results** elsewhere, cheap. **Shortlist #3.** |
| OrthoFoundation-L (not timm) | Authors' knee-MRI fine-tuning T+ (vs baselines not extracted) | MIT repo; DINOv3 + OAI/fastMRI terms by derivation (**UNVERIFIED**) | no (DINOv3 hub code; timm remap **UNVERIFIED**) | not run (ViT-L) | **Potential** highest of all; cost highest. Frozen-feature stretch member. |
| RadImageNet ResNet50 (not timm) | Paper T+ (knee ACL/meniscus); 2025 re-test T=; this competition T= (+0.006, single seed) | MIT repo; weights possibly CC-BY-NC-SA (**UNVERIFIED**) | no (torchvision ResNet50 + state_dict) | not run | Mixed results, old architecture. Optional diversity. |
| `caformer_s18`, `mambaout_tiny`, `hiera_small_abswin_256`, `eva02_small_patch14_336`, `vit_small_patch16_dinov3`, `vit_base_patch16_dinov3` | lumbar 4th/5th U (CAFormer); others 0 | Apache/MIT/DINOv3 | yes | 684 / 295; 666 / 463; 590 / 378; compile failed / 562 (S/16), / 240 (B/16) | No reason to prefer over the shortlist. |
| EUPE ConvNeXt, InternImage, TransNeXt, Vim | — | FAIR-NC / compiled CUDA | no | — | Excluded (`backbones.md` §3.8). |

## 7. Verdict [opinion]

1. **Milestone 5 baseline: `convnext_tiny.in12k_ft_in1k`, compiled with `torch.compile` for training.** Read mean/std from the timm `pretrained_cfg` per checkpoint (§2.2). fp16 autocast for T4 inference, checked against fp32 on OOF.
2. **Milestone 5 checkpoint A/B, 2 seeds each, same code**: `convnextv2_tiny.fcmae_ft_in22k_in1k` and `convnext_tiny.dinov3_lvd1689m` (lower encoder LR for DINOv3, `backbones.md` Open question 4). Adopt a winner only if it clears the noise floor (~0.002 macro OOF) on both seeds. Expect a null (§2.2).
3. **Milestone 7, ranked**: (1) CoAtNet `coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`; (2) DINOv2 ViT-S/14; (3) EfficientNetV2-S. Stretch: OrthoFoundation-L frozen features.
4. **ConvNeXt V2: weakened.** Speed was an eager-mode artefact (1.1–1.2× compiled), the licence matches the winner licence, and "not better" was untested rather than tested. It stays out of the baseline because nothing shows it beats V1 on medical data and backbone swaps here measure at the noise floor, and it gets a cheap A/B arm instead.
5. **Where the time should go instead**: the forum consensus that report labels, Series/Slice construction and crop geometry move the score (§2.1, §2.2, [738339](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/738339)) agrees with `models.md` §5 and PLAN milestone 6.

**Corrections to the earlier notes, in one place:**

| Note, section | Said | Correction | Source |
|---|---|---|---|
| backbones.md Summary, §3.3, §4, §6.2 | V2 "~2× slower" | 1.12× (inference) / 1.24× (training) under `torch.compile` on the A5000; ~2× only in eager (and on the T4, where Triton is unsupported) | §4 of this note; Triton README |
| backbones.md §3.3, §5 | CC-BY-NC "Legal grey zone under §3.14. Avoid." | Winner licence is itself CC-BY-NC 4.0; host: prize money does not make NC use commercial (datasets); weights question unanswered | rules.md §5–6; [733965](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/733965), [735121](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735121) |
| backbones.md §3.3 | Gain "bigger with a larger model", so Tiny gains little | Like-for-like IN-1k gain is +0.8 to +1.1 at every size up to Base; Tiny loses only to a different V1 training recipe; V2-T wins all three robustness sets at 224 | ar5iv 2301.00808; timm results CSVs |
| backbones.md §3.4, §6.3.2 | DINOv3 ConvNeXt "most promising … for focal Findings at 384²" | Chest X-ray gain is at 512²; tie with DINOv2 at 224²; two negative anecdotes here | arXiv 2510.07191; [740162](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/740162), [740610](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/740610) |
| models.md §3.3, Open question 8 | OrthoFoundation weight release UNVERIFIED | Released (MIT repo, Git LFS, ViT-L/16 from DINOv3-L, ~0.9 M knee MRI slices) | [ytrsk/OrthoFoundation](https://github.com/ytrsk/OrthoFoundation) |
| models.md §3.3 | RadImageNet: evidence of benefit "not established" | Direct knee-MRI evidence exists (+4.8/+4.5 AUC), contradicted by a 2025 re-test, null-ish here | PubMed 36204533; arXiv 2508.17567; NTejas-1 README |
| models.md §1, §8 | "validate fp16 inference (overflow) before relying on it on the T4"; bf16 training "if convenient" | bf16 autocast on the T4 is emulated ~50× slower and cost one participant 0.14 AUC through a time guard; inference must be fp16 | [744230](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/744230) |
| models.md §2.5, backbones.md Open question 5 | Forum and other Kaggle write-ups unreadable | Readable through `r.jina.ai`; findings in §2 | — |
| models.md §8 | Baseline checkpoint `convnext_tiny.fb_in22k_ft_in1k` | Use `convnext_tiny.in12k_ft_in1k` by default (288 collapse of the fb checkpoint) | timm results CSV |

## Open questions

1. **Seed noise floor on our pipeline** (`models.md` Open question 6) — needed before reading any of the A/B arms in §7.2. The forum's 0.0020 is for a different pipeline.
2. **T4 eager/fp16 throughput and fp16 numerics** for ConvNeXt-T, ConvNeXt V2-T, CoAtNet and DINOv2-S at 256² (`models.md` Open question 2). Does `torch.compile` work at all on sm75 with Triton 3.6 (unsupported, but possibly functional)?
3. **CoAtNet variant and size**: which CoAtNet the 0.95 reports used is not stated except `coatnet_rmlp_2_rw_384` in one pipeline. Measure 41 M (`rmlp_1_rw2`) vs 73 M (`2_rw`) on our CV.
4. **ConvNeXt V2 weights licence**: the host's answer to [735121](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/735121), if it comes before 2026-10-22.
5. **OrthoFoundation**: does the checkpoint load into timm `vit_large_patch16_dinov3` with a key remap; its normalisation constants; what baselines its paper compares against; and whether DINOv3-Licence and OAI/fastMRI terms carry over to a frozen-feature use in a Submission.
6. **RadImageNet weights licence**: is the PyTorch ResNet-50 checkpoint CC-BY-NC-SA as the forum post says? Not stated in the repo README.
