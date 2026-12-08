# Image-only ABC: four scale enhancers, three fusions, two-stage wavelet reconstruction

> **Latest training update:** four equal-weight heads and LR drops at15/30/60
> are now CLI defaults. See [IMAGE_FOUR_HEAD.md](IMAGE_FOUR_HEAD.md).
> Older two-head settings/counts below remain historical references.

> **Version note:** This document describes the original v1 A/B operators.
> The training CLI now defaults to upgraded v2/v2; see [IMAGE_AB_V2.md](IMAGE_AB_V2.md).
> Pass `--a_version v1 --b_version v1` to reproduce the architecture/parameter
> count documented below. C, losses and evaluation remain unchanged.

This is the latest requested pure-image network. It does **not** use CLIP,
Qwen, text caches, an external detector, SAM, Mamba, or MSP. Older experiments
are retained, but use the new `Train_image_abc.py` / `Test_image_abc.py` entry
points for this model. Previous full-model checkpoints are incompatible;
initialize with the original PVTv2-B2 backbone checkpoint.

This is an implementation of the agreed candidate design, not a claim of
publication novelty or improved medical segmentation accuracy.

## Network and module details

Input352 RGB → PVTv2-B2 → native F1/F2/F3/F4 with channels64/128/320/512
and resolutions88/44/22/11. The original encoder stages remain serial and
unmodified: A acts on each output branch, not on the next encoder stage input.
All PVT parameters are fine-tuned.

**A, four independent instances, native channel counts:**
GroupNorm → split into local DWConv3/GELU and pooled-context attention.
Query uses every original-scale location, K/V use a grid of at most4x4; linear
attention projections have64 channels and4 heads. Output projects back to
native channels, concatenates with the local branch, projects1x1 and adds to
the original feature with a channel scale initialized1e-3. Grid dimensions
are clamped to input dimensions. This is pooled-KV cross-attention, not
quadratic full-resolution self-attention. No extra masks/labels enter A.

Enhanced F4 →1x1/GN/GELU projection to128 → D4.

**B, three independent instances:**
Deep feature resized to skip size; deep and enhanced skip separately project
to128 using1x1/GN/GELU. Their concatenated global average vector → MLP →
two128-channel score sets. Softmax is across the TWO SOURCES, not channels.
Weights are `0.25 + 0.5*softmax(scores)`: each in[0.25,0.75], the pair sums1.
Two weighted tensors concatenate →3x3/GN/GELU → add the projected deep feature.
This controls source/channel mixture, not per-pixel confidence or a hard mask.
The floor is an experimental setting, not tuned evidence.

D4 + enhanced F3 → B → D3 at1/16;
D3 + enhanced F2 → B → D2 at1/8;
D2 + enhanced F1 → B → D1 at1/4.
Auxiliary1x1 head is attached to **D2 AFTER the second B**.

**C, one module containing two independent reconstruction stages:**
Only D1 enters C; there is no second F1 bypass.
Each stage:
1. Orthonormal2x2 Haar split into LL,LH,HL,HH. For odd shapes replicate-pad
   bottom/right, then crop after inverse. LH is column change, HL row change.
2. Low-frequency LL → local nonlinear residual block (DW3/GN/1x1-expand/GELU/
   1x1-compress with scale1e-3).
3. Concatenated high bands → grouped depthwise3/GN/GELU/pointwise channel
   mixing, producing three joint high-frequency residuals. Refined LL produces
   sigmoid channel/spatial gates for these residuals. High-band scale starts1e-3.
   Add corrections to ORIGINAL high bands; do not assume all high frequencies
   are boundaries (reflections/folds can also be high frequency).
4. Inverse Haar reassembles refined bands at the **same** stage-input size.
5. Explicit bilinear upsample →1x1/GN/GELU projection and local residual block;
   add a separately projected, upsampled stage-input shortcut.

Stage1:128 channels at1/4 →64 at1/2. Stage2:64 at1/2 →32 at original size.
Haar inverse is NOT the upsampling operator. It cannot recover information
already lost by the encoder; the reconstruction benefit remains a hypothesis.
The local residual block uses channel expansion2x. All gates/features are
image-derived, never generated from ground-truth masks.

Final1x1 head on C output → binary raw logits. Forward returns `(main,aux)`,
both resized to exact input size. Training uses raw logits; inference uses
main only, sigmoid then the configured historical evaluation normalization.
Default segmentation parameters: **27,448,066 (27.45M)**, all trainable.
GPU latency and memory are not measured here.

## Install and correctness check

Use a working PyTorch/torchvision/timm environment compatible with upstream
PVTv2-B2. Checked here on CPU torch2.15.0 with timm1.0.22. Also needs NumPy/Pillow.
No transformers, mamba-ssm, SAM or wavelet package is required. Haar operations
are differentiable native PyTorch tensor operations with no custom CUDA.

```bash
cd HSNet
python check_image_abc.py
```

Checks: Haar roundtrip, energy preservation for even sizes, inverse gradients,
odd-size handling; full real-PVT forward352/448 and353x355; full backward and
finite gradients in every trainable parameter; auxiliary attachment; all
individual ablations and combined plain baseline. Tests use random weights.
A synthetic one-epoch optimization → held-out selection → strict checkpoint
reload → native-size PNG export is also checked. This does not validate actual
PVT pretrained weights, RTX4090 training or six-metric accuracy.

## Training

Directory layout: each train/val root contains `images/` and `masks/`. Pairing
is by stem (jpg image + png mask supported), not independent sorted zip.
Ambiguous/missing/extra pairs and mismatched dimensions fail. Train/val duplicate
image bytes are rejected; this does not establish patient-level independence.
Use your fixed1305 training and145 validation split. Do not train on all1450
and simultaneously use the145 subset as independent validation.

```bash
python Train_image_abc.py \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/image_abc_seed42 \
  --epochs 100 --batchsize 8 --seed 42
```

The backbone file must be the original flat PVTv2-B2 state dict; load is strict
except unused classifier head. A missing file is an error, not silent random
initialization. No cached text/data generation is needed.

Defaults:352 input, scales0.75/1/1.25 rounded to256/352/448, one optimizer step
per scale, AdamW5e-5 and weight_decay1e-4; halve lr before epochs15,30;
gradient norm clipping0.5; main structure loss +0.4 auxiliary structure loss.
Structure loss is weighted BCE plus weighted IoU, same family as HSNet.
100 means exactly100 epochs. These schedules/weights are controlled initial
settings, not optimized defaults or guarantees of performance.

Default augmentation is OFF to permit comparison to recent no-spatial-augment
experiments. Add `--augment` for paired horizontal/vertical flips and random
0/90/180/270-degree rotations now that text no longer constrains location.
Keep the same augmentation setting across every ablation/reference. Image
resampling is bilinear; mask resampling nearest-neighbor. Training input size
must be a multiple32; the model itself also handles nonmultiple image sizes.

Only held-out validation selects ONE best.pth for all test datasets; last.pth
is also saved. No test image/mask set is read during training. Validation uses
continuous soft Dice at original mask dimensions; sigmoid then historical
per-image minmax normalization, without per-image decimal rounding.
`--no_minmax` disables normalization consistently for validation and test export.
Use a fresh save directory per run; run.json/history.jsonl record settings.
There is no resume or pretrained full-model conversion option in this version.

## Ablations, separate controlled runs

- `--disable_a`: A becomes identity on all four scale branches.
- `--disable_b`: remove channel weighting, retain independent projections,
  ordinary concat→3x3/GN/GELU and deep residual. This removes B's proposed
  weighting mechanism, not the necessary decoder fusion itself.
- `--disable_c`: remove wavelet reconstruction and full-resolution stages;
  predict from D1 and bilinearly resize logits to input. Head channel count
  adjusts accordingly, so corresponding checkpoints are not interchangeable.
- All three flags together: plain progressive image decoder reference.

Run the plain reference first, then A only, C only, full model, and further
necessary controls. The no-C comparison changes compute: a same-compute
ordinary two-stage refinement is an additional scientific control, not
implemented as a hidden alternative in this version.

## Final testing

```bash
python Test_image_abc.py \
  --checkpoint ./model_pth/image_abc_seed42/best.pth \
  --test_path ./dataset/TestDataset \
  --output ./result_map/image_abc_seed42
```

Exports five dataset directories (CVC-300, CVC-ClinicDB, Kvasir, CVC-ColonDB,
ETIS-LaribPolypDB). The benchmark exporter expects paired directories for
consistency checks, but predictions and output dimensions use original images,
not mask content. Network inference takes only images. Use the same working
six-metric evaluator as earlier experiments on these exported probability PNGs:
meanDic, meanIoU, wFm, Sm, meanEm, MAE. No fabricated metric values are included.

## Scope

PVTv2 is the existing pretrained encoder. Pooled cross-attention, source
weighting, Haar decomposition and residual convolution are established
building blocks requiring attribution. This code follows the latest agreed
module roles; their combination is not by itself proof of novelty. Compare
against an independently reproduced HSNet under identical split/selection/
evaluation settings; historical results from different protocols are not an
apples-to-apples baseline.
