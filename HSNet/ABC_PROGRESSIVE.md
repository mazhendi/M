# Progressive ABC candidate — 2026-12-03

Select the new architecture explicitly; the historical default remains v3.

```bash
cd HSNet
python Train.py --fusion_variant abc_progressive --channel 64 --batchsize 16 --train_save ./model_pth/abc_progressive/
python Test.py --fusion_variant abc_progressive --channel 64 --pth_path ./model_pth/abc_progressive/PolypPVT.pth --result_path ./result_map/abc_progressive/
```

Provide the existing dataset directories and PVTv2-B2 ImageNet checkpoint at
`pretrained_pth/pvt_v2_b2.pth`. A missing checkpoint currently emits a warning
and uses random initialization; check this before comparative training.
Use an environment with compatible PyTorch/CUDA, timm, torchvision,
mamba-ssm and its compiled selective-scan extensions. The existing loader and
evaluation scripts also require their usual image/scientific Python packages.
No training results or accuracy improvement are claimed for this candidate.

## Graph

- Native encoder channels: 64, 128, 320, 512; scales 1/4, 1/8, 1/16, 1/32.
- New A: at E1/E2, LN → half-width projection → local DW3×3 in parallel
  with the sum of DW1×5/DW5×1 → concatenate → GELU → restore → LayerScale
  → input residual. Instances have independent weights.
- New B: at E3/E4 BEFORE common-width projection. LN/reduction, independent
  original-resolution and half-resolution streams, each DW3×3 + official
  Mamba. Four oriented raster scans share one Mamba instance within a stream;
  the two streams and stages have independent parameters. Restore spatial
  coordinates and sum four scans, resize coarse result, concatenate/fuse,
  LayerScale and input residual. Pooling uses an explicit floor target for odd
  dimensions. This is not a custom linear SSM or a silent CPU replacement.
- Project each refined feature to 64 channels. D4 is the projected deepest
  feature. Three C instances combine X3/D4, X2/D3, X1/D2 respectively.
- Simplified C: resize deep feature to skip size, project each input; let s,d
  denote these projected features. F=Conv1×1(cat(s,d)). Output is
  `s + d + LayerScale(Compress(GELU(DW3×3(Expand(LN(F))))))`.
  Expansion is 2; LN is per-pixel across channels. No grid sampling, offsets,
  positive/negative differences, cross gates, or multi-scale MLP branches.
- Four independent 1×1 heads return full-input-resolution **logits**, finest
  first. Sum four existing structure losses for training. Final-only inference
  uses outputs[0], followed by resize/sigmoid; no MSP or logit summation.
  Existing saved-mask min/max normalization is retained for protocol continuity.
- `simple_c` is a separate C-only comparison using legacy A/B; it is NOT the
  new complete ABC network. The complete candidate is `abc_progressive`.

The earlier generated image placed some inference arrows before the head;
code uses the head logits. New checkpoints do not match historical ABC weights.
A and B residual scales initialize to 1e-3, as does C. No accuracy advantage is
implied by the small residual initialization.

## Checks

```bash
python check_abc_progressive.py
# On the target CUDA machine with official mamba-ssm installed:
python check_abc_progressive.py --cuda
```

CPU checks passed for A/C shapes/gradients, exact zero-scale C residual,
rectangular decoder tensors, and oriented scan restoration with a deterministic
indexing probe (not Mamba validation). An additional full PVTv2 forward/backward
check passed at 64×96 with B explicitly disabled and width64. CUDA/official
Mamba forward/backward, peak memory, speed and actual training are pending.

For controlled module ablation, instantiate HSNet with `use_a=False`,
`use_b=False`, or `use_c=False`; keep channel, optimizer, data split, evaluation
and seed fixed. No-C retains input projections/resizing and returns s+d.
The basic operators are established methods; novelty requires comparison with
related work and module-level experiments.
