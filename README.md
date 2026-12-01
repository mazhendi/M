# HSNet ABC — multi-scale linear SSM and difference MLP

Current model: `HSNet/lib/pvt.py`. This supersedes the earlier HSNet-PD prototype at repository root and the earlier regional-Mamba/spatial-alignment implementation.

## Architecture

- PVTv2-B2 encoder, four projections to 32 channels by default.
- A: directional (1×5 then 5×1 depthwise convolutions) and contextual (3×3 then 5×5) branches, gated by their features and resized deep context. Applied at three skip levels.
- B: deepest level only. Two independent, symmetric branches with 3×3 depthwise convolutions at dilation 1 and 3, LayerNorm, raster-order sequence SSM, reshape and pointwise projection. Direct concatenation and residual fusion. No scale-selection block.
- SSM: globally learned, input-independent diagonal transition, input/output matrices and channel steps. Negative continuous transitions and zero-order-hold discretization. A causal DWConv1D and SiLU precede the recurrence; an input-derived output gate wraps it. State resets on every call. One sequence per image, no four-direction scanning. This is a conventional linear SSM wrapper, not selective Mamba.
- C: resize and project shallow/deep features; feed opposite signed differences to two independent LN–Linear(C,2C)–GELU–Linear(2C,C) paths. Channel-wise LayerScale initialized at 0.001 controls residual corrections. Concatenate corrected features and fuse with Conv3×3–GN–GELU. Applied at three decoder levels.

The model has four independent 1×1 prediction heads. Each returns full-input-resolution raw logits, finest to coarsest. **MSP and learned scale-weight prediction are absent.** Training uses four equal structure losses, and inference applies sigmoid to the equal sum of four logits.

## Usage

Use PyTorch 2.x, matching torchvision, and timm==0.6.13. Run original scripts from the HSNet directory. Obtain datasets and backbone initialization separately as described in HSNet/README.md.

```python
from lib.pvt import HSNet

model = HSNet()  # optional ./pretrained_pth/pvt_v2_b2.pth
p1, p2, p3, p4 = model(images)
probability = (p1 + p2 + p3 + p4).sigmoid()

# Explicit random initialization / ablations
model = HSNet(pretrained=None, use_a=True, use_b=True, use_c=True)
```

Missing default backbone weights emit a warning and use random initialization. New model checkpoints require retraining and matching channel/module settings. Older original-HSNet and HSNet-PD decoder checkpoints are incompatible.

Input is RGB with both dimensions at least 32. `channel` must be a positive multiple of 8. The SSM uses a portable PyTorch sequential reference implementation without custom CUDA extensions; GPU speed and mixed-precision training have not been benchmarked.

## Validation

CPU checks passed for all eight A/B/C switch combinations at 65×97 with four-output BCE backward, finite gradients for every active parameter, full-model 352×352 inference, strict checkpoint reload and SSM state-reset determinism. Full model: 25,017,604 parameters. Dataset accuracy, clinical performance and publication novelty remain unvalidated.

## Attribution

Encoder and training framework originate from [baiboat/HSNet](https://github.com/baiboat/HSNet), Zhang et al., *Computers in Biology and Medicine* 150 (2022), 106173. Upstream code is subject to its research/education-use terms in HSNet/README.md. State-space recurrence is a standard diagonal linear state-space formulation; no claim of originating the SSM mechanism is made.
