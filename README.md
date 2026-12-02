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
