# Native HSNet module replacement — candidate, 2026-12-03

This version returns to the upstream HSNet computation graph. It is not
abc_progressive, not the compressed-channel v3 decoder, and not a validated
accuracy improvement. No new three-module ABC claim is made.

## Upstream module audit

Source: https://github.com/baiboat/HSNet/blob/9d3986a8ada19314bdf6884fed3690ddc0b987ec/lib/pvt.py
Content blob: 76cca1cf02932319ae1d6a25c27509eb1d565646.
`lib/hsnet_upstream.py` is the unmodified source snapshot for attribution and
reference checks. Its unused experimental classes are not new contributions.

| Paper name | Code | Actual role and active positions |
|---|---|---|
| CSA | HybridAttention / hb1,hb2,hb3 | Same-size skip processing at E3=320, E2=128, E1=64 channels. Splits channels into halves; one half supplies ECA channel weights, the other supplies a spatial weight and local convolution; cross-weights the halves, concatenates. hb0(512) is allocated but not called. |
| HSC | HybridSenmentic / hs0,hs1,hs2 | One deep input, NOT a two-input fusion operator. Patch embedding + attention/FFN branch and convolution bottleneck branch are multiplied internally, then upsampled x2. Transitions 512→320, 320→128, 128→64. Its result is multiplied with the corresponding CSA skip OUTSIDE HSC. |
| MSP | dc1–dc4 / GAP / fc1,fc2 | Four decoder features projected to64, BN/GAP, sum, MLP, sigmoid producing four coefficients. Each coefficient weights one prediction logit. The implementation uses sigmoid, not normalized softmax. Historical evaluation sums the four weighted resized logits. |

Upstream HSC assigns `k = q.reshape(...)` in forward; its original attention
key tensor is not used there. This is retained in reference/keep_hsc modes to
avoid silently changing the baseline. BasicConv2d defines ReLU but forward
returns Conv+BN only; the snapshot is preserved as written.

## Exact retained topology

```
D4 = transferlayer(E4)                              #512, 1/32
D3 = HSC0(D4) * CSA(E3)                             #320, 1/16
D2 = HSC1(D3) * CSA(E2)                             #128, 1/8
D1 = HSC2(D2) * CSA(E1)                             # 64, 1/4
```

The replacement decoder inherits the upstream `forward` unchanged. Native
widths, deepest 1x1+BN transfer, x2 bilinear upsampling (align_corners=True),
external products and four prediction heads remain. `--channel` is ignored
for these native variants because widths are determined by the original graph.
Inputs must be divisible by32; odd incompatible shapes raise an explicit error.
Four raw logits are resized to input size and supervised with the existing four
structure losses. Default replacement inference is finest head only, no MSP.

## Candidate replacements

**DetailContextCSA** replaces only hb1/hb2/hb3: normalize all channels; local
DW3x3 in parallel with DW1x5+DW5x1; concatenate, 1x1+GELU, ECA channel
calibration, small residual addition to the input. It keeps the same input/output
shape and preserves a direct skip path. It does not split away half the detail
channels or mix deep decoder features into CSA.

**LocalContextHSC** replaces only hs0/hs1/hs2: 1x1+BN+GELU channel transition;
local depthwise branch plus pooled-context branch on a grid no larger than4x4;
resize context, concatenate/mix and apply a small residual correction; x2 resize.
The purpose is separate native-channel transition from low-cost contextual
correction. It does not add Mamba or full-resolution quadratic attention.
Established convolutions, ECA, normalization and residual FFNs are reused;
novelty and efficacy need related-work comparison and independent ablations.

MSP is removed by default; optional MSP is for explicit controls only. This
is NOT a third learned replacement module. Residual scales initialize to1e-2.
These are testable design choices, not guaranteed optimal choices.

## Run

From `HSNet/`, provide the original datasets and ImageNet PVTv2-B2 checkpoint
at `pretrained_pth/pvt_v2_b2.pth`. Native variants fail explicitly if the requested
checkpoint is missing rather than silently training a random backbone.

```bash
# Both replacements, no MSP. Separate checkpoint directory is essential.
python Train.py --fusion_variant hsnet_replace --batchsize 16 --train_save ./model_pth/hsnet_replace/
python Test.py --fusion_variant hsnet_replace --pth_path ./model_pth/hsnet_replace/PolypPVT.pth --result_path ./result_map/hsnet_replace/
```

Use the same module flags during training and checkpoint evaluation:

| Variant | Arguments |
|---|---|
| Original modules, no MSP | --fusion_variant hsnet_replace --keep_csa --keep_hsc |
| New CSA only, no MSP | --fusion_variant hsnet_replace --keep_hsc |
| New HSC only, no MSP | --fusion_variant hsnet_replace --keep_csa |
| Both new modules, no MSP | --fusion_variant hsnet_replace |
| Original modules + original MSP | --fusion_variant hsnet_reference |
| Both replacements + MSP (explicit control) | --fusion_variant hsnet_replace --with_msp |

`hsnet_reference` forces original modules and MSP regardless of replacement flags.
`--prediction_mode auto` follows model defaults (MSP=sum; no MSP=final).
To isolate module contributions, use `--prediction_mode final` consistently for
all no-MSP ablations, reporting all five datasets/six metrics with fixed seeds.
To isolate MSP removal against the original sum protocol, use
`--prediction_mode sum` for both original+MSP and original-modules/no-MSP.
Then separately compare final vs sum on the same checkpoint. Keep data split,
pretraining, augmentation, loss weights, schedule and checkpoint criterion fixed.
No-MSP checkpoints and MSP checkpoints have different state dictionaries.
New wrappers store the model under `native.*`; historical checkpoints require
matching variant/key mapping, not strict=False silent loading.

## Verification performed

`python check_hsnet_replace.py`

- Compared all four original-reference logits INCLUDING MSP with the exact
  upstream implementation under identical weights at64x96: matching.
- Verified the inherited decoder forward is exactly the upstream function.
- Original/original, new/original, original/new and new/new: four-head shape,
  backward pass, finite replacement gradients, actual native execution order.
- Full new model forward at352x352 and448x448; finite output logits, four full
  resolution maps, final-only policy and incompatible-input rejection.
- CPU validation only. CUDA timing, memory and segmentation accuracy pending.

Parameter counts include the unused upstream hb0 for baseline compatibility:

| Configuration | Parameters |
|---|---:|
| Original modules + MSP | 29,849,657 |
| Original modules, no MSP | 29,778,933 |
| New CSA only, no MSP | 29,758,703 |
| New HSC only, no MSP | 26,702,560 |
| Both replacements, no MSP | 26,682,330 |

Do not compare these counts with prior v3 as though v3 retained the upstream
native-width decoder: it did not. Fewer parameters do not prove faster inference
or improved segmentation.
