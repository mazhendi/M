# Region prediction + residual detail refinement

A-v2 x4 and B-v2 x3 are unchanged. The region head is attached after
B's final 1/4-resolution fusion. C restores the same feature to full size;
the final 1x1 head predicts an additive residual and is zero-initialized.
`final_logits = resize(region_logits) + residual_logits`.
Outputs: `(final_logits, resized_region_logits)`.
Loss: weighted structure(final,GT) + 0.4 * weighted structure(region,GT).
Both losses are boundary-weighted BCE + weighted soft IoU.
No detach between region/final; at initialization final equals region exactly.
C receives zero gradients on the first step due to the zero residual head;
its gradient becomes active after that head starts learning.
This is a new candidate structure, not an established accuracy improvement.

## Train/test only

No validation folder or validation split is used. Train on the complete
TrainDataset. Each epoch reports five per-image mean Dice scores, their
sample-count-weighted mean, and their equal-dataset macro mean.
Default `--selection test_weighted` saves best.pth by sample-count-weighted
test Dice; this uses test labels for model selection and must be disclosed.
`--selection last` instead exports last.pth without test-based best selection.
Tests never backpropagate. Both modes record their selection rule in run.json.
Training Dice logging uses soft Dice with +1 smoothing and optional per-image
minmax; it is not the official six-metric evaluator. Use the existing evaluator
on exported PNGs for final six metrics.

```bash
cd HSNet
python Train_region_refine.py \
  --train_path ./dataset/TrainDataset \
  --test_path ./dataset/TestDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/region_refine_v2_seed42 \
  --a_version v2 --b_version v2 --aux_weight 0.4 \
  --epochs 100 --batchsize 8 --lr 5e-5 --weight_decay 1e-4 \
  --lr_milestones 15 30 --seed 42 --augment \
  --selection test_weighted
```

Other defaults: width128,352 input, scales0.75/1/1.25, gradient norm clip0.5.
Augmentation is opt-in; the command enables it to match the supplied run.json.
Use a fresh save directory; no resume support. Previous dual/four configs remain
loadable for inference using their original saved config. Dual and region-refine
can have matching tensor keys despite different meanings, so do not change an
old checkpoint config to force this graph. Initialize the new run from the
original flat PVTv2-B2 weights.

```bash
python check_region_refine.py
python Test_image_abc.py \
  --checkpoint ./model_pth/region_refine_v2_seed42/best.pth \
  --test_path ./dataset/TestDataset \
  --output ./results_region_refine
```

The existing test exporter restores `region_refine` from checkpoint config and
returns the additive final output only. No model parameters are frozen.
