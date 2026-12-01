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
