# Pairwise LTI-SSM verification

2026-12-09: 11 tests passed in47.686s on CPU via
`python -m unittest discover -s tests -v`.

New checks exercise the actual diagonal LTI-SSM, without mocks:
- FFT convolution agrees with explicit ZOH recurrence in float64, including
  input and all parameter gradients (rtol1e-9 for gradient comparison).
- Superposition, shift behavior, no future leakage/circular convolution and
  finite gradients on12544-token input.
- Exact tensor identity for B0(G23,G12), B1(G34,G23), C(coarse,fine), auxiliary
  from coarse. No standalone F1/F4 decoder bypass. All-parameter gradients.
- Strict train/deploy checkpoint reload and C folded parity on synthetic inputs.
- Full synthetic pairwise-SSM train/resume/deploy/predict/evaluate/benchmark
  pipeline, including exact resumed weights and legacy compatibility.

`python check_ssm.py --device cpu` and the same command with `--amp` both PASS:
width64, backward on2x64x96, finite outputs at256/352/448, 25,119,627 parameters.
CPU bf16 autocast is not a CUDA performance or fp16 validation.
No real training dataset, CUDA measurements or accuracy improvements claimed.
C trained-checkpoint folding issue is not declared fixed; thresholds unchanged.
Historical checks follow below.

# Adjacent topology verification

2026-12-09: `python -m unittest discover -s tests -v` passed 8 tests in37.391s on CPU.
The new topology test uses real ChannelB as a CPU reference, not a mock Mamba.
It checks independent pair inputs, A/B resolutions, same-resolution C inputs,
1/8 auxiliary placement, all-parameter finite gradients, rectangular outputs,
C folding and strict checkpoint reload. The end-to-end pipeline test now uses
adjacent topology: training, exact resume, deployment, prediction and six metrics.
Legacy model and missing-topology checkpoint regressions also pass.

Official MambaB is unchanged; its CUDA full-network execution for adjacent topology
is NOT verified here. Run `python check_mamba_gpu.py --topology adjacent` locally.
No actual dataset training, accuracy improvement, throughput or VRAM measurement
is claimed by these CPU checks. Historical verification follows below.

# Current Mamba B verification scope

New CPU component tests cover1/3/5 branches, gated FFN, four-direction indexing
on rectangular inputs and gradients. Existing channel-model regressions remain
applicable to old checkpoints and unchanged A/C/data/training/metrics.
New Mamba CUDA execution has NOT been verified in this CPU-only environment.
Use `python check_mamba_gpu.py` on the local CUDA environment before training.

Current combined CPU regression:7 tests passed in39.023seconds. These include
3 new component/legacy tests and4 existing channel-baseline tests. No official
Mamba kernel is mocked or replaced in these checks.

## Earlier channel-baseline verification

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
