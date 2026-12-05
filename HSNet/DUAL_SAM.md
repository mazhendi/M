# DualSAM: image-only SAM2.1 + high-resolution detail encoder

This is a new experimental model (`--fusion_variant dual_sam`), not an HSNet
module swap. Historical models are preserved. No accuracy/novelty advantage is
established. Earlier generated images contain incorrect arrows and repeated
blocks; the computation below and source code define this implementation.

## Exact graph

Input: ImageNet-normalized RGB BCHW, H/W divisible by32. Both encoders receive
the same complete image. No manual prompts, crops, ground-truth boxes or mask
inputs are used at inference. The full SAM prompt/memory/mask-decoder stack is
NOT used: only its official Hiera-B+ pretrained image trunk is retained.

- Global encoder: official SAM2.1 Hiera-B+ (112/224/448/896 at1/4,1/8,1/16,1/32).
  A at each stage end: LN -> Conv1x1(C,C/4) -> DW3 -> GELU -> Conv1x1(C/4,C)
  -> channel scale(init1e-3) -> add input. Adapted output enters the next stage,
  not merely an output-only adapter. Original trunk parameters are frozen and
  kept eval, while all four adapters train. Autograd remains enabled through
  frozen later stages so early adapters can receive gradients.
- Detail encoder: residual depthwise CNN, widths32/64/128/256/256 at
  1/2,1/4,1/8,1/16,1/32. Downsampling is Conv3 stride2 + GroupNorm + GELU;
  each stage adds a DW3/GELU/Conv1x1 residual.
- B3 at1/16 and B4 at1/32, independent weights. Each projects both inputs to
  decoder dim128; pre-LN semantic Q attends detail K/V in nonoverlapping7x7
  windows with4 heads. Padded keys are masked. Add projected semantic input;
  pre-LN pointwise FFN(expand2)+residual; concatenate original projected detail
  and fuse with1x1. No semantic mask multiplies the detail path.
- Deepest seed concatenates B4 output and raw L4 detail. D3 concatenates resized
  seed, B3 and raw L3. D2 concatenates resized D3,G2,L2. D1 concatenates resized
  D2,G1,L1. Each fusion uses Conv1x1/GN/GELU -> Conv3/GN/GELU. Resize targets
  exact skip sizes; no accidental double upsampling.
- Coarse1x1 head on D1 generates Pc at1/4.
- C at1/2 takes D1,L0,Pc. D1/L0 project to32 each, resize D1/Pc to L0 size,
  concatenate and project to32 -> U. Region path DW5/GELU/Conv1x1; detail
  path DW3/GELU/DW3. Concatenate/project + U -> Z. Conv1x1 -> delta logits;
  add resized Pc. No hard mask or coarse prediction gating. Original-image
  resize and sigmoid happen after this logit update.
- Return `(final_logits, coarse_logits)`, both resized to original input size.
  Train existing weighted-BCE+IoU structure loss(final)+aux_weight*loss(coarse),
  default aux_weight0.4. Evaluate final only; optionally export both heads.

## Dependencies and pretrained weights

Use a compatible Linux/WSL NVIDIA PyTorch environment. Install matching PyTorch
and torchvision first, then the existing HSNet dependencies (including timm).
Install official SAM2 separately; do not confuse SAM2 and SAM2.1 checkpoints:

```bash
git clone https://github.com/facebookresearch/sam2.git ../sam2-official
# Tested source revision; retain Meta's upstream license and attribution.
git -C ../sam2-official checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
SAM2_BUILD_CUDA=0 python -m pip install -e ../sam2-official
```

The optional SAM postprocessing CUDA extension is not used by this encoder-only
model; PyTorch GPU kernels are still used normally. Obtain the official
`sam2.1_hiera_base_plus.pt` from
https://github.com/facebookresearch/sam2#model-description . Place at
`pretrained_pth/sam2.1_hiera_base_plus.pt`. The loader extracts exactly
`model['image_encoder.trunk.*']` and loads the unwrapped official trunk strictly,
then inserts A. Wrong architecture, missing weights or wrong key layouts fail.
No automatic weight download, incompatible checkpoint conversion or silent
random-initialized training is provided. Old PVT weights are not used.

## Run from HSNet/

```bash
python check_dual_sam.py --cuda --sam2_checkpoint ./pretrained_pth/sam2.1_hiera_base_plus.pt

python Train.py --fusion_variant dual_sam --sam2_checkpoint ./pretrained_pth/sam2.1_hiera_base_plus.pt --dual_dim 128 --train_path ./dataset/TrainSubset/ --val_path ./dataset/ValDataset/ --seed 42 --batchsize 4 --lr 1e-4 --epoch 101 --aux_weight 0.4 --train_save ./model_pth/dual_sam/

python Test.py --fusion_variant dual_sam --dual_dim 128 --pth_path ./model_pth/dual_sam/PolypPVT.pth --result_path ./result_map/dual_sam/
```

Batch4/lr1e-4 are initial experiment choices, not measured optima. The default
training size is352 with existing0.75/1/1.25 multiscale steps; optimizer AdamW,
weight decay1e-4 and lr halving at15/30 remain the existing training logic.
`--epoch101` executes100 epochs because the inherited loop is range(1,epoch).
Only trainable parameters enter the optimizer. Compare baselines using the same
split, seed, actual epochs and evaluation protocol. This does not alter data,
create validation splits, run training or resume an external experiment.

Independent --val_path is REQUIRED; it alone selects best weights. Five final
test sets are not evaluated during training on this route. Training and held-out
validation/test images must be disjoint; group by patient/video where available.
Use one selected checkpoint for all five final datasets and all six metrics.
Test.py uses strict full-model checkpoint loading; no SAM initialization path is
needed at test time because the trained state includes the entire frozen trunk.
`--output_head both` exports final/coarse separately for diagnosis.
`--prediction_mode sum` and legacy keep_csa/keep_hsc/disable_c/with_msp switches
are rejected for this variant; channel applies only to historical models, while
--dual_dim configures this decoder. Match dual_dim when loading checkpoints.

Inference retains legacy per-image min/max map normalization for comparability.
Consequently exported maps are not calibrated probabilities. No ETIS-based
hyperparameter/checkpoint selection or guaranteed small-polyp recovery is claimed.
Existing Train.py saves each epoch as well as best; allow substantial disk space
because the full frozen backbone is included in each checkpoint.

## Verification

Default decoder dim128 has71,748,398 total parameters and3,072,686 trainable
parameters (the original68,675,712-parameter Hiera trunk is frozen). Input graph
checks use official Hiera, not a stand-in encoder. These counts do not establish
GPU memory, speed or accuracy. HSNet wrapper two-head inference, incompatible
legacy flag rejection, missing-checkpoint failure and old parallel WMC checks
also passed. The supplied validation branch was checked to visit only val_path.

`check_dual_sam.py` verifies A gradients; B padded-window attention against an
independent unpadded computation, partition restoration and tiny maps; C all
input/parameter gradients and exact coarse bypass when correction head is zero.
It runs the REAL official Hiera-B+ architecture with all trainable gradients,
frozen-original parameters, train/eval behavior, two outputs, 352/448 shapes,
two B instances and strict state reload. With no checkpoint this is a randomly
initialized official trunk solely for graph checking, NOT pretrained validation.
Pass --sam2_checkpoint to check the real pretrained loader and --cuda for GPU.
Real pretrained numerical behavior, GPU memory/throughput, AMP, convergence and
segmentation accuracy remain unverified until run in the training environment.

Cite and retain attribution for Meta SAM2/Hiera, adapters, cross-attention and
related medical foundation-model methods. Merely combining these operators does
not establish publication novelty. No pretrained SAM weights are redistributed.
