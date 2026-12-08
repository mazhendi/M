# Polyp-PVT architecture with ABC replacements

Architecture source: Bo Dong et al., Polyp-PVT, CAAI AIR2023.
Official source: https://github.com/DengPingFan/Polyp-PVT
Please cite it; the branch topology is inherited, not a new architecture claim.
Existing PVTv2-B2 implementation and original ImageNet flat weights are reused.
This is a modular reimplementation of its topology, not a copy of its decoder.

| Original role | Replacement | Input/output |
| --- | --- | --- |
| CIM | A: MultiGranularityA | F1(64ch,1/4) -> enhanced F1 |
| CFM | B: DeepFusionB | F2/F3/F4 project to32ch; B-v2 fusions1/32->1/16->1/8 |
| SAM | C: ShallowGuidedC | projected A output resized down to1/8 + B output; B-v2 interaction + size-preserving Haar processing |

The four PVT stages remain unmodified and fully trainable. A is used ONCE
on shallow F1, not four times. C produces a1/8 feature, not the previous
full-resolution wavelet decoder. Two heads attach after B and after C.
Both logits resize to original input size. Training uses two equal weighted
structure losses (boundary-weighted BCE + weighted IoU), as the author's
public trainer. Inference SUMS their logits before sigmoid/minmax, as the
public Test.py. There is no additive detail residual or zero-initialized head.
Our ABC operators differ from CIM/CFM/SAM; accuracy/novelty is unproven.

## Train with train/test only

```bash
cd HSNet
python Train_polyp_pvt_abc.py \
  --train_path ./dataset/TrainDataset \
  --test_path ./dataset/TestDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/polyp_pvt_abc_seed42 \
  --width 32 --batchsize 8 --epochs 100 \
  --lr 5e-5 --weight_decay 1e-4 --lr_milestones 15 30 \
  --aux_weight 1 --seed 42 --augment --selection test_weighted
```

No validation split. Every epoch reports per-dataset, sample-weighted and
macro-average soft Dice. Default best.pth uses weighted test Dice, which is
test-label-based selection; it is explicit in run.json. The exact contents
of the original author's `test` selection folder are unknown; do not claim
identical selection protocols. `--selection last` avoids test-based best
selection. Checkpoints store architecture, width, output aggregation and
settings. Use a NEW output folder. This runner has no resume support.

Defaults retain our current training settings, NOT all author hyperparameters:
batch8, lr5e-5,100 epochs, LR halves15/30, clipping norm0.5,352 input and
multiscale256/352/448. The author's Train.py defaults batch16/lr1e-4 and
sums two losses. Our paired rotations are multiples of90 degrees and masks
use nearest resizing; preprocessing is not an exact original reproduction.
Width32 matches the original compact decoder; previous ABC width128 is not used.

```bash
python check_polyp_pvt_abc.py
python Test_polyp_pvt_abc.py \
  --checkpoint ./model_pth/polyp_pvt_abc_seed42/best.pth \
  --test_path ./dataset/TestDataset \
  --output ./results_polyp_pvt_abc
```

Use the existing six-metric evaluator on exported native-size PNGs.
Training soft Dice logging is not the official final six-metric evaluation.
Old ABC checkpoint files require their original model/test entry point;
initialize this new model with original PVTv2-B2 backbone weights.

Implementation checks passed: full PVT352/448 forward, all-parameter backward,
strict checkpoint reload, synthetic one-epoch train/test/checkpoint export.
Default width32 total parameters:25,043,336. CPU checks do not establish
GPU throughput or real-dataset accuracy.
