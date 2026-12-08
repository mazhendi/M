# Restored v2 dual-head training

Default: PVTv2-B2, A-v2 x4, B-v2 x3, unchanged wavelet C.
Two raw-logit outputs: final prediction after C, and auxiliary prediction
attached to the second B at 1/8 resolution. Both resize to input size.
Loss: `structure_loss(main,GT) + 0.4 * structure_loss(aux,GT)`.
Structure loss is boundary-weighted BCE + weighted soft IoU (+1 smoothing).
AdamW, lr5e-5, weight_decay1e-4, batch8,100 epochs, input352,
multiscale256/352/448, norm clipping0.5. LR halves before epochs15 and30:
1-14:5e-5;15-29:2.5e-5;30-100:1.25e-5.
A/B remain v2. Parameters:29,817,672 at width128.
Validation is mandatory and selects one checkpoint. Augmentation remains
opt-in (`--augment`); use the same setting as your previous run.

```bash
cd HSNet
python Train_image_abc.py \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/image_v2_dual_restored_seed42 \
  --a_version v2 --b_version v2 --supervision dual --aux_weight 0.4 \
  --lr_milestones 15 30 --epochs 100 --batchsize 8 --seed 42
```

Use a fresh output directory. This script does not resume training.
Previous four-head checkpoints remain testable through their saved config,
but cannot be strictly loaded into the dual-head architecture.
Explicit `--supervision four --lr_milestones 15 30 60` retains the previous
four-head ordinary BCE/IoU experiment. This is no longer the default.
