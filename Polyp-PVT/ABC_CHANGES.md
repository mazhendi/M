# ABC substitution inside the official Polyp-PVT code tree

This directory is based on the official repository:
https://github.com/DengPingFan/Polyp-PVT
Architecture attribution: Dong et al., Polyp-PVT, CAAI AIR2023.
Use is subject to upstream's research/education-only terms in README.md.

Only lib/pvt.py's PolypPVT class is replaced by an ABC implementation with
its original constructor and two-output forward signature. Original helper
classes remain as reference but are not instantiated by the modified model.
Additional files lib/polyp_pvt_abc.py and lib/image_abc.py supply our operators.

- A on F1 replaces CIM (local + pooled-context attention).
- B fuses projected F2/F3/F4 to1/8, replacing CFM.
- C fuses aligned shallow/deep1/8 features with Haar processing, replacing SAM.
- Channel width32, two1/8 heads, both resized to input size.
- Train.py uses equal boundary-weighted BCE+IoU for both outputs.
- Test.py sums both logits before sigmoid/minmax.

Test.py, utils/dataloader.py, utils/utils.py, lib/pvtv2.py, train.sh and
test.sh retain the official source text. Train.py now batches evaluation only;
its optimizer, losses, LR schedule, data selection and save logic are retained. This is the entry point
requested by the user, NOT HSNet/Train_polyp_pvt_abc.py.

## Run from this directory

```bash
cd Polyp-PVT
# Put original flat backbone weights in pretrained_pth/pvt_v2_b2.pth.
# Put full training and test data in dataset/TrainDataset and dataset/TestDataset.
bash train.sh
bash test.sh
```

The unmodified official training additionally requires
`dataset/TestDataset/test/images` and `dataset/TestDataset/test/masks`
for best-checkpoint selection. That selection directory's original contents
are not established. Populate it deliberately; it is not created or silently
filled by this change. If it contains benchmark test labels, best selection
uses test labels. The code also logs five benchmark datasets every epoch.
There is no required validation split. Checkpoint default is
model_pth/PolypPVT/PolypPVT.pth; Test.py defaults to a different path, so use:

```bash
python Test.py --pth_path ./model_pth/PolypPVT/PolypPVT.pth
```

Official defaults: AdamW lr1e-4, weight_decay1e-4, batch16,352input,
three scales0.75/1/1.25, clamp EACH gradient element to[-0.5,0.5].
`range(1,opt.epoch)` with default100 means99 epochs. The actual LR call is
adjust_lr(...,decay_epoch=200); no LR decay occurs during default99epochs.
These differ from our previous batch8/lr5e-5/norm-clipping setup.
Augmentation defaults OFF. The original loader checks string 'True'; enable
with `python Train.py --augmentation True` if desired. When enabled it uses
old torchvision RandomRotation(resample=...), requiring a compatible version.
Do not change enhancement settings without recording them for comparisons.

The original recommended environment is Python3.8,torch1.7.1,torchvision0.8.2.
ABC attention uses batch_first and requires a modern PyTorch version; the
old official environment alone is not sufficient for these replacement modules.
Use modern torch/torchvision with augmentation OFF for the unchanged scripts.
Enabling old rotation augmentation needs an explicit compatibility patch.
Other upstream dependencies
include timm,numpy,Pillow,matplotlib,scipy,opencv-python,thop.
Official scripts assume CUDA. Model-only CPU checks do not replace real
GPU training or establish accuracy. Baseline weights need the original model;
start ABC training from the original PVTv2-B2 backbone checkpoint.

The upstream README's original model description/results apply to the original
Polyp-PVT, not this ABC variant. Cite the source architecture; no measured
accuracy improvement or novelty claim is made here.

CPU verification passed: original Train.structure_loss backward on ABC outputs,
original PolypPVT constructor/pretrained loading, all parameter gradients,
strict state-dict reload and352/448 output shapes. Run `python check_abc.py`
from this directory. Full official CUDA training has not been run here.

## Batched per-epoch evaluation

Train.py `test()` uses --eval_batchsize8 and --eval_workers4 by default.
The original test_dataset transforms and sorted file pairing are reused.
Each image still gets its own original-size interpolation, sigmoid, NumPy
minmax, soft Dice(+1), rounding to4decimal places BEFORE dataset averaging.
Masks are not resized or stacked. No autocast is added; no gradients recorded.
The five logging datasets and separate `test` selection directory still both
run each epoch. No assumption is made that their contents are identical.
The prediction exporter Test.py remains original/single-image.

```bash
python Train.py --eval_batchsize 8 --eval_workers 4
python check_batch_eval.py
```

Batch1/2/8 with workers0 match the original sequential formula in the CPU
synthetic test, including mixed native sizes and empty/full masks. Multiworker
execution is not verified in this restricted cloud environment; use
`python check_batch_eval.py --workers 0 2` on the local machine. Different
GPU kernels/batch shapes may change tiny floating-point values and close-tie
checkpoint selection; no bitwise identity guarantee or measured speedup is
claimed. Actual epoch time needs measurement on the user's4090/storage.
A running Python process does not hot-reload this change; it takes effect on
the next launch. The original trainer has no resume option; do not restart an
active run assuming its optimizer/epoch state will automatically continue.
