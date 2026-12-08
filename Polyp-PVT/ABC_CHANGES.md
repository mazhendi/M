# Official Polyp-PVT + ABC: train only

Architecture: official Polyp-PVT shallow/deep topology, CIM/CFM/SAM replaced
by A/B/C. Original source: https://github.com/DengPingFan/Polyp-PVT
Respect upstream research/education-only terms and cite Dong et al.,CAAI AIR2023.
A enhances F1; B fuses F2/F3/F4; C mixes aligned shallow/deep1/8 features.
Two heads use equal weighted BCE+IoU; Test.py sums both logits.

## Current entry point: no evaluation during training

```bash
cd Polyp-PVT
python Train.py --train_save ./model_pth/PolypPVT_ABC_trainonly/
```

Only dataset/TrainDataset/images and masks are read in training. No validation
split, test folders, per-epoch test Dice, best-model selection or automatic final
test are used. --test_path/--eval_batchsize/--eval_workers are no longer train
arguments. Test.py remains a separate official prediction-export script.

Each epoch saves <epoch>PolypPVT.pth and last.pth as raw state dictionaries.
After normal completion final.pth contains the final epoch's weights; it is
NOT the best on any test or validation set. Use a NEW output folder to avoid
mixing historical test-selected best files with this experiment.

```bash
# After training, export five-set predictions using the SAME final checkpoint.
python Test.py --pth_path ./model_pth/PolypPVT_ABC_trainonly/final.pth
```

Run the existing official six-metric evaluator on exported maps separately.
There is no required TestDataset/test merged selection folder anymore.
Test.py still requires the five datasets when you choose to run testing.

## Preserved training settings

AdamW lr1e-4,weight_decay1e-4,batch16,352input,multiscale256/352/448,
elementwise gradient clamp[-0.5,0.5], equal two-head structure losses.
Official loop range(1,opt.epoch) means --epoch100 trains99epochs; --epoch101
trains100epochs. The original LR call uses decay_epoch200, so no decay occurs
in the default99epochs. No training-core/optimizer/schedule changes here.

Augmentation defaults OFF. Original string flag --augmentation True enables
old RandomRotation(resample=...), requiring an explicit compatibility update
on modern torchvision; it was not silently changed here.
Load original flat PVTv2-B2 weights from pretrained_pth/pvt_v2_b2.pth.
ABC attention requires modern PyTorch. Dependencies include torchvision,timm,
Pillow,numpy,matplotlib,scipy,opencv-python,thop. Official training assumes CUDA.

## Verification and ongoing runs

Train-only syntax/static checks and checkpoint-save dispatch checks pass;
training core is text-identical to the prior official trainer. Full forward/
backward checks were performed on the unchanged model in the previous change.
This change was not rerun as full CUDA training in the cloud.

An already running process will not hot-reload updates. The official trainer
has no optimizer/epoch resume support; do not assume restarting continues the
existing run. Saved raw weights alone do not restore optimizer or RNG state.
Historical batch-evaluation helper remains available but Train.py no longer
calls it. Model effectiveness and actual total runtime require measurement.
