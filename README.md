# HSNet ABC redesign

The current model is in `HSNet/lib/pvt.py`. Run the upstream training and testing scripts from the `HSNet` directory.

- A: semantic-conditioned directional/context structure enhancement at three decoder levels.
- B: regional-continuity Mamba-style selective state-space block at the deepest level. Region sequences use four parallel scan orders with shared weights and are restored to their original coordinates before fusion.
- C: local 3×3 correspondence, bounded sampling offsets, and feature alignment at three decoder levels.

```python
from lib.pvt import HSNet
model = HSNet()  # loads ./pretrained_pth/pvt_v2_b2.pth when available
# Explicit random initialization and ablation switches:
model = HSNet(pretrained=None, use_a=True, use_b=True, use_c=True)
p1, p2, p3, p4 = model(images)
```

Use PyTorch 2.x, a matching torchvision, and timm==0.6.13. Inputs are RGB with both spatial dimensions at least 32. Each output is a raw binary logit at input resolution. The original four-head loss and summed-logit inference interfaces remain usable. New decoder weights require retraining.

The selective SSM uses input-dependent step sizes and state input/output parameters, a negative diagonal transition matrix, causal depthwise sequence convolution and an output gate. This repository uses a PyTorch reference recurrence based on the Mamba formulation (Gu and Dao, arXiv:2312.00752). It does not use the optimized mamba-ssm CUDA kernel. Runtime and CUDA training remain unbenchmarked. Regional pooling uses stride 2 with a maximum 16×16 token grid. These are implementation choices requiring ablation.

CPU checks passed for forward/backward on all eight A/B/C switch combinations at 65×97, finite gradients including A gates, SSM transitions and C offsets, and full-model inference at 352×352. Full configuration has 24,987,952 parameters. Dataset accuracy has not been measured.

The earlier HSNet-PD prototype remains at repository root. Its diagrams and checkpoints describe that earlier implementation. Use the model in HSNet/lib/pvt.py for the current ABC architecture.

---

# HSNet-PD

HSNet-PD is a binary polyp-segmentation research model built on the four-stage
PVTv2-B2 encoder used by [HSNet](https://github.com/baiboat/HSNet). It adds two
independently switchable decoder components.

| Component | Implementation | Ablation |
| --- | --- | --- |
| Pyramid fusion | At each of three decoder stages, resize deeper context to the skip resolution, predict a spatially varying per-channel gate from both inputs, and refine their sum with a depthwise-separable residual block. | `adaptive_fusion=False` uses plain addition with the same refinement block. |
| Detail refinement | Subtract the shallow feature's local average, then combine that residual with the finest decoder feature and its raw logit to learn a logit correction. | `detail_refinement=False` removes the correction branch. |

## Setup and CPU check

Run from the directory containing this README. Install a matching PyTorch and
torchvision pair for your device, then install timm and clone the upstream code.

```sh
python -m pip install torch torchvision
python -m pip install timm==0.6.13
git clone https://github.com/baiboat/HSNet.git upstream-hsnet
git -C upstream-hsnet checkout 9d3986a8ada19314bdf6884fed3690ddc0b987ec
PYTHONPATH="$PWD/upstream-hsnet" python smoke_test.py
```

The CPU check exercises all four ablations with the real encoder on
65 × 97 input, checks the four output shapes, and verifies gradient flow.
The full configuration has 25,029,829 trainable parameters at width 64.

## Training and inference

`HSNetPD()` starts with random initialization. Pass
`pretrained="pretrained_pth/pvt_v2_b2.pth"` to load a flat PVTv2-B2 backbone
state dictionary. Use RGB images with both spatial dimensions at least 32.

The forward pass returns four one-channel logits at input resolution, ordered
from finest to coarsest. For a like-for-like comparison, reuse the upstream
four-head structure loss and the upstream sum of logits at inference.

To use the upstream scripts locally, copy `hsnet_pd.py` next to
`Train.py` and `Test.py`. In both scripts replace the HSNet import with
`from hsnet_pd import HSNetPD`. In `Train.py` construct the model with
`HSNetPD(pretrained="./pretrained_pth/pvt_v2_b2.pth").cuda()` and set a
separate `--train_save` directory with a trailing slash. In `Test.py`
construct it with `HSNetPD()` and pass the new model's checkpoint via
`--pth_path`. Use the same ablation settings for training and checkpoint
loading. Full upstream HSNet checkpoints have a different decoder layout.

Use the same data split, backbone initialization, augmentation, loss and
evaluation settings for the original HSNet baseline and all four HSNet-PD
configurations. Use a separate validation split for checkpoint selection and
reserve held-out test sets for final evaluation. The CPU check measures
implementation correctness; benchmark measurements require dataset training.

## Upstream attribution

Wenchao Zhang, Chong Fu, Yu Zheng, Fangyuan Zhang, Yanli Zhao and Chiu-Wing
Sham. “HSNet: A Hybrid Semantic Network for Polyp Segmentation.”
*Computers in Biology and Medicine*, 150, 106173 (2022).

This extension contains the new decoder and tests. The upstream encoder is
loaded from a separate local checkout and remains subject to the upstream
research and education use terms.
