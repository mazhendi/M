# Parallel multi-scale WMC candidate

Select `--fusion_variant hsnet_wmc_parallel`. Existing `hsnet_wmc` and other
variants are retained unchanged. This changes placement/connections, not the
internal A/B/C operations. No accuracy improvement is established.

| Path | Computation | C input width | Resolution |
|---|---|---|---|
| F1 | A64(E1) | 64 | H/4,W/4 |
| F2 | A128(E2) | 128 | H/8,W/8 |
| F3 | B320-to-128(A320(E3)) | 128 | H/8,W/8 |
| F4 | B512-to-320(transfer(E4)) | 320 | H/16,W/16 |

The encoder remains PVTv2-B2 at native widths64/128/320/512. Each path depends
only on its own encoder output after encoding: no recursive decoder, external
multiplication, concat-residual skip fusion or extra fusion module is allocated.
A is unchanged WaveletRefinement. B is unchanged MambaReconstruction including
its final x2 bilinear resize. Two independent B instances replace the three
serial B stages. B still uses official four-direction Mamba; no CPU fallback.
The existing deepest Conv1x1+BN transfer is retained.

C is the same ScaleAttentionPrediction operator, configured for the actual input
widths(64,128,128,320). Only its input projection dimensions change; attention,
FFN, scale embeddings and prediction logic remain unchanged. C aligns all maps
to F1 resolution. F2 and F3 have the same spatial size but different encoder
receptive fields, so these are four feature levels, not four distinct resolutions.
Four auxiliary Conv1x1 heads match the four branch widths. Forward returns
(main,p1,p2,p3,p4), all raw input-resolution logits; inference uses main only.

## Training

No optimizer, learning-rate schedule, loss or selection-policy changes are made.
Keep data split, seed, augmentation, batch size and budget fixed for comparisons.
Loss stays structure(main)+0.25*sum(structure(aux)), configurable with existing
--fusion_aux_weight. Independent --val_path is required; only validation Dice
selects weights. Five final test datasets must not select checkpoints.
The existing loop range(1,epoch) means --epoch101 executes100 epochs; the default
--epoch100 executes99. Match the actual budget of your comparison run explicitly.

From HSNet/, with the usual pretrained_pth/pvt_v2_b2.pth and real CUDA Mamba:

```bash
python check_hsnet_wmc_parallel.py --cuda
python Train.py --fusion_variant hsnet_wmc_parallel --train_path ./dataset/TrainSubset/ --val_path ./dataset/ValDataset/ --seed 42 --batchsize 16 --train_save ./model_pth/hsnet_wmc_parallel/
python Test.py --fusion_variant hsnet_wmc_parallel --pth_path ./model_pth/hsnet_wmc_parallel/PolypPVT.pth --result_path ./result_map/hsnet_wmc_parallel/
```

New topology, head widths and parameter keys require fresh training. Do not resume
from an old WMC checkpoint or overwrite previous weights. Existing --keep_csa,
--keep_hsc and --disable_c controls work: original CSA/HSC at the same parallel
placements, and mean auxiliary logits without C. These are controls for this
new topology, not the original HSNet baseline. --with_msp remains rejected.

## Checks and limits

check_hsnet_wmc_parallel.py checks post-encoder branch independence via gradients
and perturbation, feature widths/resolutions, five-head backward, 352/448 forward
and strict state reload using an explicitly mocked scan only inside tests. It
also checks real A/C with an explicit original-HSC control and disabled-C mean
output. The production model has no mock or alternative scan fallback.
--cuda additionally runs real official-Mamba full-model forward/backward at352.
Real CUDA, mixed precision, batch16 memory, speed and segmentation accuracy have
not been validated here. Fewer B stages does not by itself establish a speedup.
Retain existing HSNet, PVTv2, Mamba, wavelet and attention attribution.
