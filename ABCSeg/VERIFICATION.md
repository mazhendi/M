# Verification

CPU environment: Python3.12, PyTorch2.15.0+cpu, torchvision0.29.2+cpu,
timm1.0.22. Requirements specify compatible minimum versions, not identical
CUDA runtime packages.

`python -m unittest discover -s tests -v`:4 tests passed in43.186seconds.
- Default-width full PVT network routing A x3/B x2/C x1 and all-parameter gradients.
- Raw logits64/352/448, strict deployed checkpoint loading, folded C parity.
- Nontrivial BN affine/running statistics and rectangular border folding parity.
- 256-threshold Dice/IoU/E curves match legacy formulas to1e-12 on random,
  empty and full ground truths. All six wrapper outputs remain finite.
- Complete synthetic two-epoch train-only run with a partial batch, epoch1
  checkpoint resume and exact final model equality on CPU, including LR milestone.
- Data audit, original-size PNG prediction before/after deploy, CSV metrics,
  model-only benchmark, synchronized deterministic augmentation,0/1 masks.

The reference metric's specificity calculation emits a divide-by-zero warning
for all-foreground synthetic masks; specificity is not one of the reported six
metrics and does not affect the checked Dice/IoU/E values. The production
histogram evaluator does not calculate specificity.

Default trainable parameters:25,091,987. This is not a speed measurement.
No real training data, externally downloaded ImageNet checkpoint or GPU is used
in these tests. The synthetic pretraining fixture checks loading compatibility,
not pretrained representation quality. Multiworker and CUDA performance are
not established here. Checkpoints are intended for trusted local experiments.
