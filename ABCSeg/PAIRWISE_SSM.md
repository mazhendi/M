# Pairwise ordinary-SSM segmentation

Default: `topology=pairwise`, `b_type=ssm`, A3/B2/C1.

## Exact graph

- PVTv2-B2 F1/F2/F3/F4 project to width64.
- Independent adapters concatenate adjacent shallow and resized-deep features,
  then 1x1/GN/GELU compress. Original A enhances each result:
  G12 at1/4, G23 at1/8, G34 at1/16.
- Fine B: `B0(deep=G23, skip=G12)` ->1/4.
- Coarse B: `B1(deep=G34, skip=G23)` ->1/8.
- The Bs are parallel and have independent parameters. G23 fans out to both.
- Original C receives `(region=coarse_B, shallow=fine_B)`, aligns to1/4,
  and performs its unchanged fusion and RepDetail refinement.
- C -> main head; coarse B -> auxiliary head. Resize logits to input size.
- No independent F1/F4 bypass into B or C. A and C operators are unchanged.

## B internals

Deep resize and dual projections -> concat/reduce -> parallel ordinary1x1,
DW3x3, DW5x5 with GN/GELU -> concat/reduce plus local residual -> four-direction
sequence pack and LayerNorm -> ordinary diagonal LTI-SSM -> restore/average
four directions ->1x1 output projection plus context residual. No FFN or gate.

The SSM has16 states per channel. Continuous A is negative diagonal;
positive learned per-channel step and zero-order-hold discretization yield
`h[t] = a*h[t-1] + b*u[t]`, `y[t] = c*h[t] + D*u[t]`, zero initial state.
A/B/C/step parameters are learned and independent of input tokens. They are
shared across four directions within a B, but not across B instances.
This is not Mamba, a selective SSM, S4, or a frequency-attention module.
The exact finite impulse kernel is evaluated via zero-padded FFT convolution
(at least2L-1 points); float32 under AMP, float64 for double tests.
FFT is the numerical implementation of the LTI recurrence, not a new
frequency-domain mechanism. No Python token loop or selective_scan_cuda required.
Directions are row-major/column-major raster sequences and their reversals;
states do not reset at individual row/column boundaries.

## Run

Use existing PyTorch environment with `requirements.txt`; no Mamba extension
is required for this default. No dependencies are installed on the user's PC
by this code change.

```bash
python check_ssm.py --device cuda
python train.py --config configs/default.json
```

Or `bash run_pipeline.sh TRAIN_ROOT TEST_ROOT PVT_WEIGHTS RUN_DIR`.
Training remains train-only: fixed100 epochs, batch8, lr5e-5, AdamW WD1e-4,
lr halves at15/30, sizes256/352/448, weighted BCE+IoU main+0.4aux, seed42.
No validation/test selection. Inference uses main only. Evaluation retains
five per-dataset results, six metrics, macro and sample-weighted aggregates.

Old `legacy` and `adjacent` configurations/checkpoints retain their exact graphs.
The former adjacent-Mamba default is saved in `configs/adjacent_mamba.json`.
New pairwise SSM requires fresh PVT initialization, not resume from old segmentation
weights. Resume, predict/deploy/benchmark read the saved topology and B type.

C folding remains optional and strictly checked in deploy.py; no tolerances
were loosened to hide the trained-checkpoint discrepancy reported previously.
An unfused final.pth can be used directly with predict.py if folding fails.
No claim is made that this design improves scores or real GPU speed; measure both.
