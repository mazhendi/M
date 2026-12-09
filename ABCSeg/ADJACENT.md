# Adjacent-scale ABC architecture

The default configuration now uses `topology=adjacent`, `b_type=mamba`.
A, MambaB and DetailC internals are unchanged. This is an untrained candidate, not a demonstrated accuracy improvement.

## Graph

1. PVTv2-B2 outputs F1/F2/F3/F4 at 1/4, 1/8, 1/16, 1/32. Project all to width64.
2. Three independent pairs: F1 + resized F2; F2 + resized F3; F3 + resized F4. Each concatenation is compressed by 1x1 Conv/GN/GELU and passed to one original A.
3. Five streams: projected F1, A(F1F2), A(F2F3), A(F3F4), projected F4. Pair fusions do not consume each other's output.
4. B0(F4, A(F3F4)) -> 1/16; B1(B0, A(F2F3)) -> 1/8; B2(B1, A(F1F2)) -> 1/4. Original B performs its own bilinear alignment.
5. C(B2, projected F1) -> 1/4; C receives same-resolution inputs here. Original C resize is a size-preserving operation in this graph.
6. Main head follows C, auxiliary head follows B1 at 1/8. Both raw logits resize to input size; inference uses main only.

Each A/B instance has independent weights. C folding affects only its four linear BN branches.

## Training and evaluation

Training settings remain unchanged: AdamW lr5e-5, weight decay1e-4, batch8, 100 epochs, lr halves at15/30, three training sizes256/352/448, weighted BCE+weighted IoU, main+0.4aux, seed42. No validation or test data are read during training. Fixed final checkpoint is evaluated after training. No best-on-test selection.

```bash
python check_mamba_gpu.py --topology adjacent
python train.py --config configs/default.json
```

Run GPU acceptance in the existing working Mamba/CUDA environment before a full run. The added B at1/4 has four times the token count of a B at1/8; do not assume speed or VRAM remain unchanged.

## Compatibility

Configs/checkpoints missing `topology` retain the legacy A3/B2/C1 graph, including old channel-B checkpoints. Explicit `topology=legacy` selects that graph. Default config selects adjacent A3/B3/C1. New topology requires fresh training from the PVT backbone; it is not compatible with strict loading of old segmentation weights. Resume checks include topology. Predict, deploy and benchmark reconstruct topology from saved config.
