# Wavelet / Mamba / Cross-scale-QKV candidate (hsnet_wmc)

This implements the latest proposed A/B/C diagram. It is NOT hsnet_abc,
hsnet_replace or abc_progressive. Original HSNet native widths remain. External skip fusion now uses
concatenation, a 1x1 projection and a deep-feature residual. No accuracy or novelty advantage is claimed.

## Implementation and corrections to generated artwork

`lib/hsnet_wmc.py`:

- **A / WaveletRefinement** replaces active CSA at E1/E2/E3. Conv1x1 with
  unchanged native width; one-level orthonormal Haar DWT; LL depthwise3x3;
  LH/HL/HH depthwise3x3 with dilation1/2/3 respectively; inverse Haar;
  Conv1x1; per-channel scale initialized1e-2; original input residual.
  Haar labels specify LH=high along width and HL=high along height. Right/bottom
  replicate padding supports odd feature sizes and inverse cropping restores the
  original size. Subbands are NOT assumed to be semantic boundaries or noise-free.
- **B / MambaReconstruction** replaces hs0/hs1/hs2 at512→320,320→128,128→64.
  Input projection X; parallel LN+official four-direction Mamba and DW3x3+
  GELU+Conv1x1; concatenate/project and ADD X to produce Z. Spatial FFN is
  LN→Conv1x1 expand2→DW3x3→GELU→Conv1x1 compress, then ADD Z and upsample2.
  Both residual nodes are additions, correcting the erroneous multiplication in
  the generated diagram. Bilinear decoder resize retains align_corners=True.
  Official Mamba1 uses d_state16,d_conv4,expand2. Row forward/reverse and column
  forward/reverse share the same Mamba within one stage; stage instances are
  independent. Reverse outputs are unflipped before spatial restoration; the
  four restored directions are summed. This is input-dependent selective scan,
  not a constant linear SSM. No scale-selection gate or CPU fallback is added.
- **C / ScaleAttentionPrediction** replaces MSP with feature-based prediction.
  D1..D4 projected to64 channels each, aligned to D1 (1/4) resolution, reshaped
  as FOUR SCALE tokens per pixel. Learned scale identities are added. Pre-LN,
  4-head QKV attention over length4, output projection and token residual;
  pre-LN token FFN expand2/GELU/compress and a second additive residual. Mean
  over the four updated scale tokens; new Conv1x1 prediction head; resize to
  input. This corrects the attention residual wiring in the image. It is not
  spatial attention over all image pixels and not a weighted sum of logits.
  Pixel chunks of4096 bound attention workspace; no dropout and no interaction
  between chunks. Chunked/unchunked outputs were numerically compared.

Backbone PVTv2-B2 and original transferlayer remain; D4 has512 channels.
At each decoder level, U = B(deep), S = A(encoder skip), and
D = U + Conv1x1(Concat(U,S)). B already upsamples by2, so no additional
upsampling is performed. Three separate projections use widths320/128/64.
A, B and C internals are unchanged from the previous WMC version. The new
connections are implemented in HSNetWMC.decode_features; the inherited decoder
forward is not used by this variant. Other variants retain their old topology.
This adds246,272 trainable parameters. Old WMC checkpoints lack these three
projections and are NOT compatible with strict loading; retrain into a new
checkpoint directory. No accuracy improvement has been established.
No new encoder branch or shared32/64-channel decoder is introduced. `--channel`
is ignored for the native graph. The unused original hb0 remains allocated for
reference compatibility. Native input dimensions must be divisible by32.

Four original prediction heads provide auxiliary supervision. `forward` returns
`(main, p1, p2, p3, p4)` as raw input-resolution logits. Train with
`structure(main) + 0.25*sum(structure(pi))`, adjustable via
`--fusion_aux_weight`. Structure loss is existing weighted BCE+IoU. Inference
uses main only, then resize/sigmoid. Existing saved-map min/max normalization
is retained for comparability; it is not calibrated probability estimation.
`--prediction_mode sum` explicitly sums ONLY four auxiliary logits, never main.

## Setup and run

Use a GPU environment with compatible PyTorch/CUDA, torchvision, timm and
**official mamba-ssm with its compiled selective-scan extensions**. Existing
Train.py/Test.py also need their normal image/scientific packages. No CUDA Mamba
installation was validated on the CPU development environment. Do not replace
Mamba with a Python recurrence or CPU stand-in for a training comparison.

From HSNet/, provide the ImageNet PVTv2-B2 checkpoint at
`pretrained_pth/pvt_v2_b2.pth`. This variant errors if it is missing.

```bash
# First run the real Mamba CUDA full-model check on the training machine:
python check_hsnet_wmc.py --cuda

python Train.py --fusion_variant hsnet_wmc --train_path ./dataset/TrainSubset/ --val_path ./dataset/ValDataset/ --seed 42 --batchsize 16 --train_save ./model_pth/hsnet_wmc_residual/
python Test.py --fusion_variant hsnet_wmc --pth_path ./model_pth/hsnet_wmc_residual/PolypPVT.pth --result_path ./result_map/hsnet_wmc_residual/
```

Training and validation roots must each contain images/ and masks/. They must
be truly disjoint: remove held-out validation images from the training subset,
and group by patient/video where metadata permits. The code does NOT create a
split or prove image/patient disjointness. No dataset is present here to audit.

For hsnet_wmc, --val_path is REQUIRED: only validation Dice selects checkpoint;
the five final test datasets are not visited during training. Other historical
variants may also opt into this route by supplying --val_path. With no val_path,
legacy variants retain their previous selection behavior for reproducibility.
Do not combine those selection protocols when claiming a fair comparison.
A seed fixes RNG initial states; it does not guarantee CUDA determinism.
Test.py runs the existing five test folders and exported maps remain compatible
with the existing Eval.py procedure. Report all six metrics under one protocol.

## Ablations

Train and test with matching flags and use separate checkpoint directories:

| Experiment | Additional flags after --fusion_variant hsnet_wmc |
|---|---|
| Original CSA/HSC + new residual connections, mean auxiliary output | --keep_csa --keep_hsc --disable_c |
| Only A, mean auxiliary output | --keep_hsc --disable_c |
| Only B, mean auxiliary output | --keep_csa --disable_c |
| Only C, original CSA/HSC | --keep_csa --keep_hsc |
| A+B, mean auxiliary output | --disable_c |
| Full A+B+C | none |

Mean output without C is an explicit baseline, not original MSP. Original MSP
is available as hsnet_reference. --with_msp is rejected for hsnet_wmc.
New checkpoints cannot be directly substituted for older model versions.

## Verification and limits

`python check_hsnet_wmc.py` passed:
- Orthonormal Haar inverse/cropping and backward for even, odd, tiny inputs.
- A parameter gradients; C gradients to all four feature levels and parameters.
- C token scale/pixel indexing; chunked vs unchunked numerical agreement.
- All three concat/residual connections, deep routing and C feature order.
- B topology plus full five-head64x96 backward and352/448 forward using an
  EXPLICIT deterministic scan probe ONLY inside tests. That is NOT a Mamba
  validation and never changes production code behavior.
- Real A/C with original HSC control and strict checkpoint reload on CPU.

`--cuda` additionally constructs the unmodified official-Mamba model and checks
352 forward/backward and finite active gradients. This real CUDA test has NOT
been run here. GPU batch16 capacity, AMP, timing, memory, convergence and
segmentation accuracy remain unverified. The higher native-width Mamba branches
may be expensive; do not infer speed from the old v3 or abc_progressive runs.

Attribution: retain upstream HSNet/PVTv2 provenance and cite Haar wavelet,
Mamba (Gu & Dao), attention/Transformer, and related wavelet/vision-SSM works
as appropriate. Combining established components does not establish novelty.
