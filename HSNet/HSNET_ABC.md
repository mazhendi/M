# Current complete ABC candidate — 2026-12-03

Select `hsnet_abc` explicitly. This is the design in the latest BC discussion:
A is region-referenced detail calibration; B is axial global/local reconstruction;
C is mean-logit bypass with two-kernel structural correction. It is NOT the
Mamba `abc_progressive`, token-based, variance-gated, or earlier `hsnet_replace`
architecture. Historical model defaults remain v3; always specify the variant.

## Files and topology

Implementation: `lib/hsnet_abc.py`; entry point `HSNet` in `lib/pvt.py`.
Original computation graph is inherited from `hsnet_upstream.Decoder.forward`.
Encoder remains PVTv2-B2; no shared-width decoder compression is introduced.

- E1/E2/E3 -> separate A instances (64/128/320 channels).
- D4 = original Conv1x1+BN(E4), 512 channels, scale1/32.
- D3 = B0(D4) * A3(E3), 320 channels, scale1/16.
- D2 = B1(D3) * A2(E2), 128 channels, scale1/8.
- D1 = B2(D2) * A1(E1), 64 channels, scale1/4.
- Four original 1x1 heads -> p1,p2,p3,p4, resized to input resolution -> C.
- Forward returns `(fused, p1, p2, p3, p4)`, all **raw logits**.
- Inference: fused logits only, resize to mask size then sigmoid. The existing
  saved-map min/max normalization remains for compatibility with past evaluation.
- Training: `L(fused) + 0.25 * sum(L(pi))`, where L is existing weighted BCE+IoU.
  `--fusion_aux_weight` controls0.25 independently of older two-head loss flags.

A: `z=LN(E)`, local `L=DW3x3(z)`, regional `R=resize(AvgPool2(z))`;
`gate=sigmoid(Conv1x1(cat(L,R,L*R)))`;
`output=E+scale*Conv1x1(L*gate)`. Channel-wise LN per pixel; residual scale1e-2.

B: project deep input to target native width as X. Local branch LN,DW3x3,GELU,
Conv1x1. Global branch LN,row self-attention,column self-attention,Conv1x1.
Four attention heads, independent parameters per axis/stage, dropout0; sequences
are restored to their original NCHW locations. Joint concatenation predicts two
independent sigmoid weight tensors WL/WG. Fuse cat(WL*L,WG*G), LayerScale1e-2,
add X and bilinear x2 upsample (align_corners=True). No token bottleneck, Mamba,
scale softmax, or direct L*G multiplication inside B. The original EXTERNAL
skip product remains; this candidate does not claim to solve its weak-response
suppression problem.

C: cat four aligned raw logits; Conv1x1(4→16)+GELU; parallel DW3x3/DW5x5;
concatenate, Conv1x1(32→1). Output mean of logits plus scale1e-2 times correction.
No variance, sigmoid gate, original MSP scalar weights, or positive/negative
branches. It cannot guarantee recovery of lesions absent from all four logits.

Basic depthwise convolutions, axial attention, sigmoid gates and residual
prediction refinement are established operators. Module novelty, accuracy,
efficiency and clinical usefulness have not been established by this code.

## Dependencies and inputs

Use the existing PyTorch/torchvision/timm environment and existing loader/eval
packages (numpy, Pillow, OpenCV, matplotlib, scipy as needed by those scripts).
No mamba-ssm dependency is needed for hsnet_abc. A compatible CUDA PyTorch build
is required for the existing Train.py/Test.py GPU commands. CPU checks use torch.
Input height/width must be divisible by32, preserving original decoder alignment.
`--channel` is ignored by this native-width variant. Put the pretrained encoder
checkpoint at `pretrained_pth/pvt_v2_b2.pth`; training fails explicitly if missing.
Missing weights do NOT silently switch to a random backbone for this variant.

Run all commands from HSNet/. Keep the existing dataset directory layouts.
Do not reuse a historical model checkpoint as a strict full-model initialization;
new parameter names/shapes and five-output API require a matching configuration.

```bash
python check_hsnet_abc.py
# Optional target-machine GPU forward/backward validation:
python check_hsnet_abc.py --cuda

python Train.py --fusion_variant hsnet_abc --batchsize 16 --fusion_aux_weight 0.25 --train_save ./model_pth/hsnet_abc/
python Test.py --fusion_variant hsnet_abc --pth_path ./model_pth/hsnet_abc/PolypPVT.pth --result_path ./result_map/hsnet_abc/
```

The existing Eval.py can evaluate the exported mask directories using the same
procedure as prior runs. This change does not introduce a new metric protocol.
Original Train.py still uses its existing evaluation/checkpoint-selection data;
check that selection set independently before reporting generalization results.
For comparisons use one fixed split, seed, schedule, selection criterion and
metric implementation, and distinguish meanEm from maxEm.

## Controlled ablations

All following runs use `--fusion_variant hsnet_abc`, return five logits and use
the same losses. Use the exact same flags in Test.py as in Train.py.

| Experiment | Extra flags |
|---|---|
| Original CSA/HSC + mean output | --keep_csa --keep_hsc --disable_c |
| New A only + mean output | --keep_hsc --disable_c |
| New B only + mean output | --keep_csa --disable_c |
| New C only + original CSA/HSC | --keep_csa --keep_hsc |
| New A/B + mean output | --disable_c |
| Full new A/B/C | none |

`--disable_c` is a MEAN prediction baseline, not original MSP. For original MSP,
use `hsnet_reference` separately. `--with_msp` is rejected for hsnet_abc.
`--prediction_mode auto` uses fused; `final` also uses fused; explicit `sum`
uses ONLY the four auxiliary logits and excludes fused to avoid double counting.
For a no-C comparison with finest head alone use the Python output index1;
`final` refers to the fused/main head rather than auxiliary p1.

## Verification

Passed CPU:
- A/B on rectangular tensors, output sizes and finite parameter gradients.
- C gradients reach all four inputs; zero correction scale and disabled-C both
  exactly equal mean logits.
- Complete native encoder/decoder at64x96: five outputs, weighted loss backward,
  finite gradients for all active parameters.
- Strict state-dict save/load round-trip preserves all five outputs.
- Full352 and448 square forward: correct dimensions and finite outputs.
- Original-module/no-C control has the same API and exact mean output.

Parameter count:28,400,509, including unused upstream hb0 retained for native
baseline compatibility. CUDA/AMP, batch16 memory/runtime, training convergence
and five-dataset six-metric accuracy remain untested here. Do not infer accuracy
improvement from these engineering checks.
