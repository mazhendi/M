> **Current: train only.** `cd Polyp-PVT && python Train.py --train_save ./model_pth/PolypPVT_ABC_trainonly/`. No per-epoch tests, validation split, merged test directory, or test-based best selection. Saves epoch weights, last.pth and final.pth. Run Test.py separately on final.pth. [Current instructions](Polyp-PVT/ABC_CHANGES.md). Older evaluation notes below are historical.

> Per-epoch evaluation now supports `--eval_batchsize 8 --eval_workers 4` in `Polyp-PVT/Train.py`. Native-size per-image official Dice and rounding, test directories and selection remain unchanged. This does not hot-reload into an already running process. See [details](Polyp-PVT/ABC_CHANGES.md).

> **Current requested implementation is in `Polyp-PVT/`: official Polyp-PVT code tree with ABC substituted inside `lib/pvt.py`. Official Test.py and DataLoader are retained; Train.py batches per-epoch evaluation while preserving losses, optimizer, LR and selection logic. Run from `Polyp-PVT`, not the older HSNet custom entries. [Setup and exact differences](Polyp-PVT/ABC_CHANGES.md). Original scripts require `TestDataset/test` for best selection. [Official source](https://github.com/DengPingFan/Polyp-PVT).

> Latest candidate: **Polyp-PVT architecture with ABC replacements**. A replaces shallow CIM, B replaces deep CFM, C replaces shallow/deep SAM interaction. Native heads at1/8, two equal weighted BCE/IoU losses, inference sums two logits. Train/test only. Use `HSNet/Train_polyp_pvt_abc.py` and `HSNet/Test_polyp_pvt_abc.py`. [Commands and precise differences](HSNet/POLYP_PVT_ABC.md). Architecture attribution: [official Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT). Real-data efficacy unproven.

> New candidate: **region prediction + residual detail refinement**, two weighted supervision losses (final1 + region0.4). Use `HSNet/Train_region_refine.py` with train/test only, no validation split. Default best checkpoint is selected by sample-weighted test Dice, explicitly recorded; this uses test labels for selection. [Commands and settings](HSNet/REGION_REFINE.md). Existing `Train_image_abc.py` remains the previous dual-head baseline.

> Default restored to **v2 dual-head**: A-v2/B-v2 + unchanged C, boundary-weighted BCE + weighted IoU, main/aux weights 1/0.4, LR halves at epochs 15/30. See [training command and settings](HSNet/IMAGE_V2_DUAL.md). Four-head ordinary-loss training is historical and opt-in.

## Latest training: four equal-weight heads, LR drops at15/30/60

Image-only training now defaults to `--supervision four --lr_milestones 15 30 60`.
Heads are final-after-C plus1/16,1/8,1/4 after the three B blocks. All four
weighted-BCE+IoU losses are summed with unit weights, no0.4 auxiliary factor.
Inference still uses final only. A/B-v2 and wavelet C operators are unchanged.

See [HSNet/IMAGE_FOUR_HEAD.md](HSNet/IMAGE_FOUR_HEAD.md) for exact settings and
commands. Starting lr5e-5 becomes2.5e-5,1.25e-5,6.25e-6 before epochs15,30,60.
Legacy dual-head checkpoints remain testable via saved configs. New four-head
runs need fresh training; no automatic full-checkpoint conversion/resume added.
CPU gradient/shape/schedule and synthetic pipeline checks passed; no real-data
accuracy improvement is claimed. Independent validation remains required.

## Current image-only upgrade: A-v2 / B-v2, same wavelet C

The `Train_image_abc.py` CLI now defaults to `--a_version v2 --b_version v2`.
A-v2 adds DW3/DW5 local routes,1/2/4-grid KV tokens with scale embeddings and
a channel FFN. B-v2 combines global channel and local spatial source scores
before bounded source softmax. Four A / three B / C topology and losses remain
unchanged. Default29.82M trainable parameters; v1/v1 remains27.45M.

See [HSNet/IMAGE_AB_V2.md](HSNet/IMAGE_AB_V2.md) for training, strict versioned
checkpoint handling, old/new ablations and verification limits. Old checkpoint
configs without version fields still reconstruct v1/v1. Pure-image inference
and the existing test entry point require no new test flags. Held-out validation
is still required; no test-set selection route is added. CPU graph and synthetic
pipeline checks passed, but GPU/medical-data benefits remain unverified.

## Latest image-only architecture: four A + three B + wavelet C

Use `HSNet/Train_image_abc.py` and `HSNet/Test_image_abc.py`. PVTv2-B2 output
branches receive four independent local/pooled-context A blocks; three B blocks
perform bounded channel-weighted skip fusion; C performs two-stage low/high
frequency Haar reconstruction and explicit upsampling. Main +1/8 auxiliary
supervision; final-only inference. No text, external detector, SAM or MSP.

See [HSNet/IMAGE_ABC.md](HSNet/IMAGE_ABC.md) for exact operators, training/testing
commands and ablations. Default27.45M trainable parameters. CPU graph/gradient,
Haar inverse and synthetic full-pipeline checks passed; real-data accuracy,
GPU training speed/memory and superiority over HSNet remain unverified.
Older experiments below are retained for reproducibility.

## Current experiment: reliable text residual on original HSNet

Use `HSNet/Train_reliable_text.py` in two separate stages: first train the
original-topology visual baseline, then freeze its weights/BN and learn region
alignment, a word-conditioned residual candidate and a utility-supervised text
selector. C is the retained visual reconstruction, not another new decoder.
MSP remains off by default; `--msp` is an explicit original-reference option.

[HSNet/RELIABLE_TEXT.md](HSNet/RELIABLE_TEXT.md) contains the exact objectives,
commands, ablations and verification limits. Validation selects one global
checkpoint/mode, including an explicit visual fallback if text never improves
validation Dice. CPU graph and synthetic two-stage pipeline checks passed;
this does not guarantee medical-data or test-set improvement. Existing older
experiments below are preserved.

## Latest text-guided model: PVTv2-B2 + frozen CLIP + A/B/C

The new implementation uses A for visual-conditioned word-token refinement,
B for word–region cross-attention at two decoder scales, and C for three-branch
multi-scale visual reconstruction. It uses `Train_text.py` and `Test_text.py`,
not the older image-only `--fusion_variant` routes. Independent validation
selects one checkpoint; final prediction uses only the main head.

See [HSNet/TEXT_POLYP.md](HSNet/TEXT_POLYP.md) for the exact graph, local CLIP
cache generation, training, prediction and ablations. Default segmentation
network:25.87M trainable parameters; frozen CLIP is cached separately. CPU
forward/backward and synthetic pipeline checks passed; no real-data improvement
or GPU accuracy is claimed. The previous variants below remain available.

## New full architecture: DualSAM

Select `--fusion_variant dual_sam`. This is a new image-only dual-encoder network,
not another HSNet decoder variant: official SAM2.1 Hiera-B+ with four trainable
A adapters + residual detail CNN; two deep B cross-attention blocks; progressive
decoder; half-resolution C additive detail reconstruction. Returns final/coarse
logits with main +0.4 auxiliary structure losses. Training requires official
SAM2.1 B+ initialization and an independent validation root; final inference needs
only the full trained checkpoint. Old models are retained.

See [HSNet/DUAL_SAM.md](HSNet/DUAL_SAM.md) for installation, checkpoint, exact
graph, training/testing commands and limitations. Real official-Hiera CPU graph
checks passed at352/448, including frozen-original/trainable-adapter gradients;
no official pretrained weights, CUDA training or segmentation accuracy were
validated here. Default:71.75M total/3.07M trainable parameters. No improvement
or publication novelty is claimed.

## New topology option: parallel multi-scale WMC

Use `--fusion_variant hsnet_wmc_parallel`. A/B/C internal operators are unchanged:
E1 -> A, E2 -> A, E3 -> A -> B, E4 -> transfer -> B; all four branches feed C.
Two parallel B stages replace three serial stages; no external skip-fusion block.
Training loss and validation-only checkpoint selection stay unchanged. New widths
and keys require fresh training in a separate directory. See
[HSNet/HSNET_WMC_PARALLEL.md](HSNet/HSNET_WMC_PARALLEL.md) for commands and checks.
CPU graph/gradient checks passed with an explicit test scan probe; real official
Mamba CUDA and accuracy remain unverified. Existing variants remain available.

## Latest candidate: wavelet A / official Mamba B / scale-QKV C

Use `--fusion_variant hsnet_wmc`. The latest revision keeps A/B/C internals fixed and replaces three external multiplicative skips with U + Conv1x1(Concat(U,A(skip))). New projection weights require retraining; use a separate hsnet_wmc_residual checkpoint directory. See [HSNet/HSNET_WMC.md](HSNet/HSNET_WMC.md) for complete commands, independent validation requirement, module controls and verification limits. Official Mamba CUDA execution and accuracy are pending; no improvement is claimed.

## Current candidate: native HSNet with new A/B/C

See [HSNet/HSNET_ABC.md](HSNet/HSNET_ABC.md) for the current axial-attention B and structural-prediction C implementation, commands, controls, and verification limits. Select `--fusion_variant hsnet_abc` explicitly. Earlier variants below are retained for historical experiments; no accuracy improvement is claimed for the new candidate.

## Recovery-path experiment: abc_cf_p2

P2 is an opt-in hypothesis test, not a validated improvement. Existing abc_cf checkpoints and inference remain unchanged; default is still v3.

P2 retains the abc_cf encoder, A, both official-Mamba B exchanges, semantic aggregation, coarse head, and final C. It adds one independent C at 1/8 before the final 1/4 C:

- R = aggregate(updated E2, resized E3, resized E4), at 1/8.
- P_coarse = coarse_head(R).
- P_mid = C_mid(updated E2, R, P_coarse), at 1/8.
- P_final = C_final(A(E1), R, P_mid), at 1/4.
- Return (P_final, P_coarse), both resized to input dimensions. No third prediction head or extra loss is introduced. Loss stays main + 0.4 auxiliary by default; inference uses final only. C_mid has independent parameters and the same definition as C_final. This adds capacity as well as a recovery stage, so a matched-capacity control is needed before attributing results to staging.

The hypothesis is that an intermediate correction before upsampling helps recovery. It may fail; it does not restore a full feature decoder or prove that C caused the abc_cf regression. A, B, width, learning rate and auxiliary weight should remain fixed in a comparison. P2 checkpoints require separate training. Do not overwrite a running abc_cf experiment or its outputs.

### Diagnose existing abc_cf weights first (no retraining)

From HSNet/:

```sh
python Test.py --fusion_variant abc_cf --channel 32 --output_head both --pth_path ./model_pth/ABC_CF/PolypPVT.pth --result_path ./result_map/ABC_CF_heads/
```

This writes final/DATASET/*.png and coarse/DATASET/*.png independently. Run the same six-metric evaluator separately on those two roots. output_head auto preserves the existing inference behavior; final/coarse exports a single selected head to the usual root; both makes the two subfolders. Explicit head choices require a two-output framework. Per-image normalization and saving convention retain the original pipeline. A lower final score identifies a possible harmful correction for that checkpoint, not a causal proof that the standalone C design is intrinsically bad.

### Optional P2 experiment

```sh
python check_abc_cf.py --variant abc_cf_p2 --device cuda --size 352
python Train.py --fusion_variant abc_cf_p2 --channel 32 --batchsize 16 --aux_weight 0.4 --train_save ./model_pth/ABC_CF_P2/
python Test.py --fusion_variant abc_cf_p2 --channel 32 --output_head both --pth_path ./model_pth/ABC_CF_P2/PolypPVT.pth --result_path ./result_map/ABC_CF_P2_heads/
```

Validation: CPU width32/64 odd-size backward and strict reload, 352/448 shapes, disabled-C equivalence, plus exact old v3/r2/msmlp/abc_cf state-dictionary/output compatibility were checked with B explicitly disabled. Test.py both-head export was exercised using a mock dataset and model, checking ten separated maps across five datasets. Full official-Mamba CUDA, accuracy and efficiency remain pending. This code does not interrupt or resume your external training process.

---

## Candidate framework: abc_cf (ABC redesign)

This is an implemented experimental architecture, not a validated accuracy improvement.
Select it explicitly; the default remains v3 and legacy checkpoint keys are unchanged.

### Actual computation graph

- PVTv2-B2 features E1/E2/E3/E4 at 1/4, 1/8, 1/16, 1/32; independent Conv1x1-GN-GELU projections to channel (default 32).
- A (LocalStructureEncoding) on projected E1 only: parallel DW3-GELU-DW3 and DW1x5-GELU-DW5x1; concat, Conv1x1, channel LayerScale(0.001), add original E1.
- B (CrossScaleContextExchange) twice, with independent weights: first E2/E3, then updated E3/E4. Within each B the update is synchronous: fine receives resized coarse, coarse receives adaptive-average-pooled fine, each concatenated with its own original feature then Conv1x1. Each stream then uses LN -> official Mamba-1 -> Conv1x1 and adds its original input. Mamba uses row-major tokens, d_state=16, d_conv=4, expand=2. There are four independent official Mamba instances in total. No serial arrow between the two fusion boxes (the generated candidate figure had this error).
- Resize updated E3 and E4 to E2 resolution; concatenate the three semantic features; Conv3x3-GN-GELU produces region feature R at 1/8. Conv1x1 produces coarse logits.
- C (MultiSourceDetailReconstruction) at 1/4: concatenate A output, resized R, and resized RAW coarse logits (2C+1 channels); Conv1x1 -> Z. Parallel detail path DW3-Conv1x1 and context path LN-Linear(C,2C)-GELU-DW3-Linear(2C,C). Concat -> Conv1x1 -> residual logit head. Add resized coarse logits. Abstract correction boxes in the figure are tensors, not extra undefined operators. No prediction masking or cross modulation. The coarse logit is both a feature-conditioning input and a direct output bypass.
- Return exactly (final_logits, coarse_logits), both resized to input HxW. No MSP, no four-output summation for this variant.

### Train and infer

From HSNet/:

```sh
python Train.py --fusion_variant abc_cf --channel 32 --batchsize 16 --aux_weight 0.4 --train_save ./model_pth/ABC_CF/
python Test.py --fusion_variant abc_cf --channel 32 --pth_path ./model_pth/ABC_CF/PolypPVT.pth --result_path ./result_map/ABC_CF/
python check_abc_cf.py --device cuda --size 352
```

Training uses structure_loss(final) + aux_weight * structure_loss(coarse). The default 0.4 is a tunable experimental choice, not a measured optimum. Test.py and Train.py evaluation use final logits ONLY for abc_cf; legacy variants retain the previous four-logit sum. Existing external runners must replace four-output unpacking and update their loss/inference accordingly. This framework changes topology and supervision together; compare intermediate ablations before attributing gains to any one module. New checkpoints require retraining and matching flags.

The existing training loop and model-selection behavior are retained. Use an independently held-out validation split at test_path/test; the script still logs the five benchmark datasets each epoch. Do not use benchmark test results for tuning. Run the baseline under the same split, seed, augmentation and training budget for comparison.

### Validation and ablations

CPU checks passed: B fine/coarse routing on odd shapes with Mamba explicitly disabled inside an isolated cell; A/C widths 32/64 and input/parameter gradients; C disabled returns resized coarse logits; full abc_cf with B disabled backward, strict state reload, and 352/448 output shapes; exact legacy v3/r2/msmlp output equality and strict checkpoint loading with B disabled. Python compilation passed. This environment has no CUDA; four official Mamba streams, full GPU backward, mixed precision, speed, memory and dataset metrics remain unverified. check_abc_cf.py provides a real CUDA forward/backward check without replacing Mamba.

Python ablations: use_a=False bypasses A; use_b=False bypasses both exchanges entirely and needs no Mamba; use_c=False returns coarse logits as final (A is also bypassed). CrossScaleContextExchange(use_mamba=False) is an explicit isolated exchange-only ablation, not a silent production fallback.

The components use established convolution, residual, Mamba and fusion mechanisms. No independent novelty or publication suitability is established by implementation. Earlier generated diagrams are conceptual; this computation description and code define the implemented variant.

---

## New C option: msmlp

Select `fusion_variant="msmlp"` for the two-input multi-scale spatial MLP module.

1. Project shallow and resized deep inputs independently to C channels.
2. Concatenate, then Conv1×1 (2C→C) to form joint feature U.
3. Apply three independent branches to U, each LN → Linear(C,2C) → GELU → DWConv3×3 → Linear(2C,C). Dilations and padding are 1, 2, and 3. All branches preserve H×W.
4. Concatenate branch outputs, Conv1×1 (3C→C) → GN → GELU.
5. Apply one channel-wise LayerScale initialized at 0.001 and add U.

The outer interface remains two inputs and one output. There are no signed differences, cross modulation, extra external feature inputs, or scale-selection gates in this C. It is repeated at the three existing decoder levels. A, official Mamba B, four prediction heads, equal deep supervision and no-MSP inference retain their existing computation.

```python
model = HSNet(channel=32, fusion_variant="msmlp")
```

From HSNet/, using the same training protocol as your v3 run:

```sh
python Train.py --channel 32 --fusion_variant msmlp --batchsize 16 --train_save ./model_pth/MSMLP/
python Test.py --channel 32 --fusion_variant msmlp --pth_path ./model_pth/MSMLP/PolypPVT.pth --result_path ./result_map/MSMLP/
```

Default remains v3, and r2 remains the earlier independent dual-branch C. Model/CLI choices support v3, r2 and msmlp. New msmlp decoder checkpoints require retraining; use matching flags when loading them.

Validation: previous v3/r2 strict state-dictionary loading and exact CPU outputs are preserved. The new C passed forward/backward at widths 32 and 64, including gradients through both inputs and all three dilation branches, enabled/disabled behavior, full-model four-output backward and strict reload, plus 352/448 inference. Full-model CPU checks explicitly disabled official CUDA Mamba B. Full CUDA Mamba training, throughput/memory and six-metric dataset evaluation remain pending. No accuracy improvement is claimed.

---

## R1 / R2 controlled experiments

Default `HSNet()` remains the v3 model. Existing v3 state dictionaries keep identical keys and computation.

| Run | channel | fusion_variant | Change |
| --- | --- | --- | --- |
| R0 / v3 | 32 | v3 | Existing baseline |
| R1 | 64 | v3 | Increase common decoder width only |
| R2 | 32 | r2 | Replace C only with dual-branch spatial MLP |
| R3 (optional) | 64 | r2 | Combine only after R1/R2 results |

R2 C processes projected shallow and resized deep features independently through LN → Linear(C,2C) → GELU → DWConv3×3 → Linear(2C,C) → LayerScale(0.001). Each correction is added to its own projected input. Corrected branches concatenate and fuse through Conv3×3–GN–GELU. There are no differences, conditioning concatenations or cross-modulation parameters in R2 C. A, official Mamba B, four heads and equal losses retain their existing paths. Earlier R2 checkpoints contain condition-projection parameters and are incompatible with this revised R2; retrain it. Default v3 remains the signed-difference baseline.

From `HSNet/`, select the following flags in your established v3 training runner:

```sh
# R1
python Train.py --channel 64 --fusion_variant v3 --batchsize 16 --train_save ./model_pth/R1/
# R2
python Train.py --channel 32 --fusion_variant r2 --batchsize 16 --train_save ./model_pth/R2/
```

Use the same initialization, seed, augmentation, data split, epoch budget, optimizer and model-selection rule as R0. These commands select architecture and output directories; the upstream Train.py is not a reproduction of any externally modified v3 runner. It retains upstream evaluation/model-selection behavior, including selection from test_path/test; supply an independently held-out validation split there for a new protocol. If changing the protocol, rerun R0 under it too.

Use matching architecture when loading checkpoints and separate result folders:

```sh
python Test.py --channel 64 --fusion_variant v3 --pth_path ./model_pth/R1/PolypPVT.pth --result_path ./result_map/R1/
python Test.py --channel 32 --fusion_variant r2 --pth_path ./model_pth/R2/PolypPVT.pth --result_path ./result_map/R2/
```

Train.py now uses `reduction='none'` for explicit pixelwise BCE. Test.py honors testsize, avoids unnecessary backbone-weight loading, and removes an unused scipy.misc import.

Validation of this change: default v3 strict checkpoint loading and outputs match the previous implementation exactly on CPU with B disabled. R1/R2 passed 65×97 forward/backward with finite gradients for all active parameters, and 352×352 CPU inference, with B explicitly disabled because this environment has no CUDA Mamba runtime. Full official-Mamba GPU runs, six-metric dataset evaluation and speed/memory benchmarks are pending. Your previously reported v3 measurements remain the baseline; no R1/R2 training results have been produced here.

---

# HSNet ABC — official multi-scale Mamba and difference MLP

Current model is in `HSNet/lib/pvt.py`. Earlier diagrams labelled Linear SSM and earlier root-level HSNet-PD files describe previous versions.

## Current architecture

- A: directional 1×5 / 5×1 and contextual 3×3 / 5×5 depthwise branches. Deep semantic context and both branch features generate gates. Three skip levels.
- B: deepest level, two symmetric branches with 3×3 depthwise convolutions at dilation 1 and 3, LayerNorm, flatten, **official `mamba_ssm.Mamba`**, reshape, and pointwise projection. Branch outputs concatenate and fuse with a residual from the original input. No scale-selection module.
- Each branch instantiates Mamba-1 with `d_model=channel, d_state=16, d_conv=4, expand=2`. The two branches have independent parameters and each processes one row-major image sequence. Official Mamba computes input-dependent selective step/input/output parameters and uses its CUDA selective scan. This supersedes the previous fixed-parameter linear SSM.
- C: opposite signed shallow/deep differences feed independent LN–Linear(C,2C)–GELU–Linear(2C,C) branches, channel LayerScale initialized at 0.001, residual corrections, then concatenation and Conv3×3–GN–GELU. Three decoder levels.
- PVTv2-B2 backbone, default projected width 32.
- Four independent full-resolution logit heads, four equal structure losses, sigmoid of equal-summed logits at inference. **No MSP or learned output scale weights.**

## Installation

Use a Linux NVIDIA CUDA environment, CUDA-enabled PyTorch with matching torchvision, timm==0.6.13, and the official [state-spaces/mamba](https://github.com/state-spaces/mamba) package with the Mamba-1 CUDA selective scan extension.

Install CUDA-enabled PyTorch first using the command appropriate to your hardware. For the current official source installation, enable the CUDA extension explicitly:

```sh
python -m pip install timm==0.6.13
MAMBA_KEEP_CUDA_BUILD=TRUE python -m pip install mamba-ssm --no-build-isolation
```

The default core-only package may import successfully but cannot execute Mamba-1 without `selective_scan_cuda`. Follow the official project's installation compatibility instructions for your CUDA/PyTorch versions. Existing older releases may have different build defaults.

## Usage

Run training/testing from the HSNet directory. Obtain datasets and optional backbone weights using HSNet/README.md.

```python
from lib.pvt import HSNet
model = HSNet().cuda()
p1, p2, p3, p4 = model(images.cuda())
probability = (p1 + p2 + p3 + p4).sigmoid()
```

Original Train.py/Test.py keep the `HSNet()` entry point. RGB inputs require both spatial dimensions at least 32. Channel width must be divisible by 8. New B weights are incompatible with the earlier linear-SSM checkpoints; retrain this version. Missing default backbone initialization emits a warning and starts the backbone randomly.

For CPU-only A/C ablations, explicitly construct `HSNet(pretrained=None, use_b=False)`. Full B uses the official CUDA implementation; no custom replacement or silent CPU fallback is provided.

## Validation and limits

For this official-Mamba integration, CPU forward/backward passed at 65×97 for all four A/C switch combinations with B explicitly disabled. Every active parameter had finite gradients. Missing Mamba dependency handling and Python compilation passed. This environment has no CUDA GPU, so full-model Mamba forward/backward, throughput, GPU memory, mixed precision and dataset accuracy remain unverified. Prior CPU full-model results belong to the superseded linear-SSM version.

## Attribution

HSNet backbone/framework: Zhang et al., *Computers in Biology and Medicine* 150 (2022), 106173, [baiboat/HSNet](https://github.com/baiboat/HSNet). Upstream research/education-use terms remain in HSNet/README.md.

Mamba: Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, [arXiv:2312.00752](https://arxiv.org/abs/2312.00752). B imports the official implementation and its dependency retains its own license. Integrating Mamba alone does not establish publication novelty.
