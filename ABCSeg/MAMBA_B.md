> Latest default topology is adjacent A3/B3/C1, not the legacy two-B graph described below.
> Original MambaB internals are unchanged. Run `python check_mamba_gpu.py --topology adjacent`.
> See ADJACENT.md for exact routing and compatibility.

# New B: 1x1/3x3/5x5 local interaction + official Mamba + gated FFN

Only B changes. A, C, two heads, main1+aux0.4 weighted structure losses,
training data, augmentation, LR/batch/scales and train-only protocol stay fixed.
This version does NOT add a frequency branch to C.

## Exact graph

Deep input -> bilinear resize +1x1/GN/GELU projection.
Skip input ->1x1/GN/GELU projection.
Concat ->1x1/GN/GELU reduction to width64 -> three parallel branches:
-1x1 ordinary convolution +GN+GELU;
-3x3 depthwise convolution +GN+GELU;
-5x5 depthwise convolution +GN+GELU.
Concat branches ->1x1/GN/GELU mix -> add reduced input.
LayerNorm -> official Mamba -> restore2D ->1x1 projection -> residual add.
GN ->1x1 expansion -> depthwise3x3 -> split -> GELU(value)*gate ->1x1 reduction
-> residual add (gated FFN).

Official `from mamba_ssm import Mamba` (Mamba-1 selective SSM),
d_model=width,d_state16,d_conv4,expand2,use_fast_path=True.
This is not Mamba-2/3 and is not described as the newest Mamba release.
Official source: https://github.com/state-spaces/mamba

2D wrapper: row-major, column-major and each reversed sequence; concatenate
four directions in the batch dimension, run the SAME official Mamba weights,
restore positions, then average. The two B blocks have independent parameters.
At352input, B runs at22x22 and44x44 after deep/skip alignment. Four directional
scans increase compute and activation memory; they are not free parallelism.
No Python per-token recurrence, no custom SSM or convolution fallback is used.
Missing mamba-ssm/selective_scan_cuda or CPU forward raises an explicit error.

## Configuration and old weights

configs/default.json now sets b_type=mamba and a fresh output path.
configs/channel_baseline.json retains the original b_type=channel settings.
Direct Python ABCSeg() retains legacy channel default for compatibility.
A saved config with no b_type is interpreted as channel, NOT Mamba.
Model loading/prediction/deployment recover b_type from checkpoint config.
Old channel checkpoints remain usable; they cannot resume as Mamba checkpoints.
Start the new B experiment from original PVTv2-B2 pretrained weights.
Do not edit an old checkpoint config to force different B operators.

## Local GPU setup

Keep your existing working CUDA/PyTorch environment. If official Mamba already
works, run the acceptance test rather than reinstalling unnecessarily.
For an environment missing the optional package, consult upstream installation
instructions. Current source defaults can omit selective_scan_cuda; where
needed request its CUDA extension explicitly (requires matching CUDA toolkit):

```bash
MAMBA_KEEP_CUDA_BUILD=TRUE pip install -r requirements-mamba.txt --no-build-isolation
python check_mamba_gpu.py
# If you plan to enable config amp=true, also run:
python check_mamba_gpu.py --amp
```

Installation compatibility depends on local torch/CUDA/compiler versions.
Requirements constrain package API versions, not guarantee a prebuilt wheel.
Do not install CPU PyTorch over the working CUDA environment.

## Train and evaluate

```bash
python train.py --config configs/default.json \
  --train-path ./dataset/TrainDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --output ./runs/abc_mamba_seed42
# Subsequent deploy/predict/evaluate commands are unchanged and read b_type.
```

The existing run_pipeline.sh also uses configs/default.json, hence now requires
CUDA Mamba. Old channel baseline: use train.py --config configs/channel_baseline.json.
There is no validation split or test-based best selection. Both supervision
weights and final-only inference remain unchanged. AMP defaults OFF.
C alone remains foldable; Mamba cannot be folded into a single3x3 convolution.

## Verification boundaries

CPU tests exercise real1/3/5 branches, gated FFN, rectangular four-direction
packing/unpacking and gradients; no fake Mamba is inserted to claim acceptance.
The original channel project's complete pipeline regression is also checked.
This cloud environment has no CUDA Mamba runtime, so the new block's CUDA
forward/backward, AMP, kernel performance, peak memory and real-data accuracy
must be verified with check_mamba_gpu.py and training in the local environment.
No speedup or accuracy improvement is promised.
