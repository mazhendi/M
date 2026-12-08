> Current default restored to **A-v2/B-v2 + unchanged C, dual supervision, weighted BCE + weighted IoU, main/aux weights 1/0.4, LR halves at epochs 15/30**. See [restored settings](IMAGE_V2_DUAL.md). Four-head settings below are historical and require explicit flags.

# Four equal-weight segmentation heads and third LR decay

Latest pure-image training defaults now use:
- A-v2/B-v2 and unchanged wavelet C;
- four raw logit outputs, resized to input dimensions;
- unit-weight SUM of four structure losses (not mean, no0.4 multiplier);
- learning rate halved BEFORE epochs15,30,60.

## Head locations

| Output index | Location | Native resolution |
| --- | --- | --- |
| 0(main) | after C, final prediction head | full input |
| 1(aux16) | after first B | 1/16 |
| 2(aux8) | after second B | 1/8 |
| 3(aux4) | after third B, before C | 1/4 |

All four predictions use the same GT mask, resized logits, and ordinary
(unweighted) BCE + soft IoU. There is no boundary pixel weighting.
For each image, BCE is averaged over pixels and soft IoU uses spatial sums:
`L_i = mean(BCEWithLogits(P_i,Y)) + 1 - (sum(sigmoid(P_i)*Y)+1) /
(sum(sigmoid(P_i)+Y-sigmoid(P_i)*Y)+1)`.
Each head loss is averaged over the batch; total loss is the SUM of all four
head losses with coefficients 1,1,1,1 (not averaged).
This is the user's explicitly selected loss; it differs from the released
HSF-Net author's boundary-weighted implementation. The old `structure_loss`
function is retained only for historical checks and is not used by this trainer.
`run.json` records `loss_name=bce_iou` and `iou_smoothing=1.0`.
Inference uses output0 only. Head locations and A/B/C remain unchanged.

## Learning rate

| Epochs | LR (initial5e-5) |
| --- | --- |
| 1–14 | 5e-5 |
| 15–29 | 2.5e-5 |
| 30–59 | 1.25e-5 |
| 60–100 | 6.25e-6 |

AdamW/weight_decay1e-4, batch8,100 exact epochs,352 input, multiscale,
augmentation flags, norm clipping0.5, independent validation selection and
final export normalization are otherwise unchanged. Four losses summed changes
gradient magnitudes; the existing gradient clipping is retained, not a claim
of equivalent optimization to the earlier main+0.4aux experiment.

```bash
cd HSNet
python Train_image_abc.py \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/image_ab_v2_four_seed42 \
  --a_version v2 --b_version v2 --supervision four \
  --lr_milestones 15 30 60 --epochs 100 --batchsize 8 --seed 42
```

These supervision/milestone flags are the new CLI defaults; explicit flags make
the experiment self-documenting. Choose the same `--augment` setting across
comparisons. Existing --val_path remains mandatory; no test-set best selection
route is added. This version has no resume support: run a fresh controlled
experiment rather than silently treating old two-head training as four-head.

Legacy two-head configs lack `supervision` and still reconstruct with direct
Python default `supervision='dual'`, allowing strict old-checkpoint testing.
New checkpoints store the supervision mode and restore automatically through
the unchanged Test_image_abc.py. Direct Python four-head construction requires
ImageABC(a_version='v2',b_version='v2',supervision='four').

For exact old training add `--supervision dual --aux_weight 0.4
--lr_milestones 15 30`; in four mode aux_weight is ignored by design.
Two new1x1 heads add258 parameters at width128: default v2/four total29,817,930.
No other A/B/C operators changed. Four-head and two-head complete weights are
not interchangeable by strict load; original PVT backbone weights are shared.

Check: `python check_image_four.py`. CPU random-weight checks cover full-PVT
352/448, four equal losses and their gradients, head placement, old two-head
strict restoration, and boundary epochs for LR changes. Synthetic one-epoch
training/checkpoint/native-size PNG export is also checked. These do not
establish GPU performance, real-data accuracy or an expected improvement.

Historical weighted-loss parity check (not the active training loss): `python check_hsf_loss_parity.py`. This compares
loss values and logit gradients against the released author formula, including
empty/full masks, soft masks, and extreme logits.
