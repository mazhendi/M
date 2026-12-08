> Current default restored to **A-v2/B-v2 + unchanged C, dual supervision, weighted BCE + weighted IoU, main/aux weights 1/0.4, LR halves at epochs 15/30**. See [restored settings](IMAGE_V2_DUAL.md). Four-head settings below are historical and require explicit flags.

# Upgraded image-only A/B (v2), C unchanged

> **Latest training update:** four equal-weight heads and LR drops at15/30/60
> are now CLI defaults. See [IMAGE_FOUR_HEAD.md](IMAGE_FOUR_HEAD.md).
> Older two-head settings/counts below remain historical references.

This implements the last agreed A/B flowcharts in the existing image-only ABC.
Four A instances, three B instances, original two-stage wavelet C, auxiliary
head after second B, main/aux losses and final-only inference are unchanged.
No text, Qwen, external detector or MSP. Proposed efficacy/novelty is unverified.

## A-v2: local and multigranularity context

1. GroupNorm input, preserving original native channels64/128/320/512.
2. Local route: parallel DWConv3/GELU and DWConv5/GELU, concat→1x1 to native width.
3. Context route: independently pool to1x1,2x2,4x4; each dimension clamped to
   actual input size. Duplicate clamped grids are omitted. Shared Linear
   projection to64, then add a learned scale embedding per grid. Normal inputs
   have21 K/V tokens (1+4+16). Original-grid queries project to64;4-head
   cross-attention reads the concatenated context, then projects to native width.
4. Local/context concat→1x1. Channel FFN=GN→1x1 expansion2x→GELU→1x1 reduction.
   FFN has an internal residual: Z+FFN(Z).
5. Output X+gamma*(Z+FFN(Z)), channelwise gamma initialized1e-3.

All four A instances have independent parameters; A remains on encoder OUTPUT
branches and does not change the features passed between PVT encoder stages.
This is not full-resolution self-attention or an added encoder.

## B-v2: joint channel/spatial source weighting

Retain deep upsample, independent1x1/GN/GELU projections, concat refinement
3x3/GN/GELU and unweighted projected-deep residual from B-v1. Width128 by default.

Let U,S be projected deep/skip features. From J=concat(U,S):
- channel route: GAP(J)→MLP→scores[B,2,C,1,1];
- spatial route:1x1 channel reduction→GN/GELU→DW3/GELU→1x1→scores[B,2,1,H,W].

Add by broadcasting, apply softmax on the TWO SOURCE dimension, then
W=0.25+0.5*softmax(scores). W has shape[B,2,C,H,W]; each source's weights lie
in[0.25,0.75] and the two sum to1 at every channel/location. Spatial scores
are shared over channels; this is an efficient factorized channel/spatial
parameterization, not an unrestricted score tensor predictor.

Output U+Refine(concat(Wdeep*U,Wskip*S)). No hard foreground mask, no GT-derived
feature weights and no claim of calibrated reliability. The0.25 floor remains
an experimental constant, not an optimized setting.

## Compatibility and version controls

Training CLI now defaults to `--a_version v2 --b_version v2`. The selected
versions are saved in checkpoint config and automatically restored by the
UNCHANGED `Test_image_abc.py`.

Direct Python `ImageABC()` deliberately continues to default to v1/v1 so older
checkpoints whose config lacks version keys still load strictly. To instantiate
the upgrade in Python use `ImageABC(a_version='v2', b_version='v2')`.

Old A/B classes and C/Haar helpers are unchanged. Do not loosely load an old
full checkpoint into v2: the newly added parameters would be untrained and
results uninterpretable. Begin controlled comparisons from the same PVTv2-B2
backbone pretrained file and training seed. Existing old checkpoints test with
their original architecture; prior experiment results are not overwritten.

## Training

```bash
cd HSNet
python Train_image_abc.py \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/image_ab_v2_seed42 \
  --a_version v2 --b_version v2 \
  --epochs 100 --batchsize 8 --seed 42
```

The independent `--val_path` remains REQUIRED. This update does not implement
test-set checkpoint selection. Keep fixed1305 train/145 val/798 final test;
if using another legitimate split report it. Test labels must not select best.

All other training settings remain as before: AdamW5e-5, weight_decay1e-4,
lr halved before epochs15,30, exact100 epochs,352 with256/352/448 multiscale
steps, gradient norm clip0.5, weightedBCE+IoU main +0.4aux; optional `--augment`
paired flips/90-degree rotations (default OFF). Use identical augmentation,
schedule, preprocessing and inference normalization for every comparison.

Four fresh runs for attribution (same C in all):

| Run | Flags |
| --- | --- |
| Original A/B | `--a_version v1 --b_version v1` |
| Upgrade A only | `--a_version v2 --b_version v1` |
| Upgrade B only | `--a_version v1 --b_version v2` |
| Upgrade both | `--a_version v2 --b_version v2` |

Existing `--disable_a/--disable_b/--disable_c` flags still work. disable_b
removes both channel and spatial weighting while retaining ordinary fusion.
Use fresh save directories; no resume/partial-full-checkpoint transfer added.

## Prediction

```bash
python Test_image_abc.py \
  --checkpoint ./model_pth/image_ab_v2_seed42/best.pth \
  --test_path ./dataset/TestDataset \
  --output ./result_map/image_ab_v2_seed42
```

The checkpoint determines module versions; no extra test flags are required.
Use the same working six-metric evaluator on the five exported directories.
No actual medical metric results are included in this update.

## Verification

```bash
python check_image_ab_v2.py
```

CPU checks include actual PVT352/448/353x355 forward, end-to-end backward,
finite parameter gradients, both local kernels and all three scale embeddings,
multigrid clamping/deduplication, spatial variation of B weights, pairwise
weight sums/bounds, auxiliary placement, mixed v1/v2 strict reload, legacy
config defaults and combined ablations. C/Haar and legacy A/B were compared
by AST against their previous source and are unchanged.

Default full-v2 model: **29,817,672 trainable parameters (29.82M)**,
versus v1/v1 **27,448,066**, increase2,369,606. C/encoder widths unchanged.
A random-initialization synthetic train→val→checkpoint→native-size PNG export
also passes; this is not validation of your real pretrained weights/data.
GPU memory/latency and accuracy improvements remain unmeasured. Standard
pyramid pooling, attention, source weighting and FFNs have prior literature;
this implementation alone is not evidence of a novel or superior method.
