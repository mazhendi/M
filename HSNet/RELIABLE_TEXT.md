# Reliable text residual adapter on HSNet (experimental)

This implements the latest **region alignment → text utility selection → visual
reconstruction** proposal, not the previous `text_polyp` ABC decoder. Existing
scripts/checkpoints are untouched. No accuracy improvement or novelty is claimed.

## What changes, and what stays

- PVTv2-B2, CSA, HSC and the original decoder/detail reconstruction are retained
  via `NativeHSNet(replace_csa=False, replace_hsc=False)`. C means this existing
  visual reconstruction role, **not a new contribution or new C operator**.
- MSP is **off by default**, respecting the previous no-MSP preference. In this
  setting visual inference uses the finest original head. `--msp` explicitly
  enables the original coefficient-weighted four-head sum reference. Use the
  same setting in BOTH stages; strict checkpoint loading rejects mismatches.
- A uses the existing decoded 1/16 feature (320 channels), projected to width128.
  Frozen CLIP word tokens are projected and masked-mean pooled. Normalized region
  and sentence projections produce a cosine logit map (temperature0.1).
- Region alignment is supervised with TRAIN masks: a5x5 morphological boundary
  band is downweighted/excluded before area downsampling, foreground/background
  losses normalized separately. No arbitrary other-image foreground negatives.
  This is a sentence-level region objective, not attribute/pixel annotations.
- B uses word cross-attention to form a small additive LOGIT correction Delta.
  Its local nonlinear correction head includes GroupNorm/GELU and a3x3 depthwise
  convolution. The final1x1 head starts with std1e-3 weights, zero bias.
- A sample-level selector uses pooled image/text features, matching-map mean/std
  and correction magnitude. Inputs to the selector are detached, so its utility
  objective does not reshape the evidence producer. Selector starts sigmoid(-2).
  Candidate=Pvisual+Delta; Final=Pvisual+g*Delta, where P denotes **raw logits**.
  It is a sample gate, not pixelwise calibrated uncertainty.
- Utility target=sigmoid((Lvisual-Lcandidate)/0.05), fully detached and computed
  from training masks only. Target is a soft relative-loss preference, not a
  correctness label or calibrated probability. No GT, oracle loss or test
  annotations enter the forward function or inference selector.
- Loss= Lfinal +0.5 Lcandidate +0.1 Lregion +0.1 Lutility. Main/candidate losses
  use original weighted BCE+IoU; all adapter terms use active-text rows only.
  All-invalid batches skip adapter optimization rather than backprop a constant.
- Batch-level optional corruption (probability0.5) cyclically swaps nonempty
  captions only, with missingness unchanged. Swapped captions are NOT assigned
  automatic negative labels: measured relative loss defines the utility target.
  Empty text dropout0.2 further trains bypass cases. Controlled attribute
  corruption is **not** implemented because unverified semantic edits would
  create another source of noise. Inference captions are never shuffled.
- Stage2 freezes ALL original visual weights AND BatchNorm statistics/dropout.
  Native features and outputs are numerically identical to the loaded baseline.
  Empty, disabled or explicitly visual-only text returns the baseline exactly.
  Nonempty captions produce a small initial correction, NOT exact initial parity.

This preserves the visual backbone and original decoder instead of replacing
them with an unverified text decoder. It cannot ensure that nonempty text never
hurts on unseen images. A learned gate is still fallible.

## Files

`lib/reliable_text.py`: network and per-sample objectives.
`Train_reliable_text.py`: separate visual/adapter runs; val-only selection.
`Test_reliable_text.py`: export visual, candidate or selected predictions.
`check_reliable_text.py`: offline correctness checks.

Reuses `utils/text_polyp_data.py` and `cache_polyp_text.py` from the previous
implementation. Use the exact same frozen English CLIP feature cache in both
stages and final test (SHA256 checked). No VLM rerun or CSV format change needed.
Train1305/val145/test798 must match the migrated `(split,dataset,filename)` keys.
Missing keys and duplicates fail. Do not use the old1450-train CSV with the145
held-out val set. Image/mask pairs match by stem, train/val identical image bytes
are rejected; patient-level independence still depends on the supplied split.

## Stage1: establish the visual baseline

Use a working PyTorch/torchvision/timm environment as for HSNet. Existing CLIP
cache is sufficient; to create one see `TEXT_POLYP.md`.

```bash
cd HSNet
python Train_reliable_text.py --stage visual \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --text_cache /mnt/d/HSNet/vlm_attrs/clip_tokens.pt \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/reliable_visual_seed42 \
  --epochs 100 --batchsize 8 --seed 42
```

PVT pretrained file is mandatory, strict flat backbone load excluding classifier.
Visual loss is sum of four original head losses; no text/adapter training.
Default noMSP is not an exact reproduction of original full-MSP HSNet. To run
that reference add `--msp` here and in Stage2. Report settings explicitly.

## Stage2: learn the text residual without changing the visual network

```bash
python Train_reliable_text.py --stage adapter \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --text_cache /mnt/d/HSNet/vlm_attrs/clip_tokens.pt \
  --visual_checkpoint ./model_pth/reliable_visual_seed42/best.pth \
  --save_path ./model_pth/reliable_adapter_seed42 \
  --epochs 100 --batchsize 8 --seed 42
```

A **trained same-topology visual checkpoint is required**. A failed previous
`text_polyp`/DualSAM/WMC checkpoint is not compatible and is not loaded loosely.
Also accepts strict raw NativeHSNet state dicts or `native.` wrappers for matching
original-topology weights. Both image and text alignment are learned in adapters,
not assumed already aligned by a linear projection. This is not a new pretrained
vision-language foundation model.

Defaults in both stages: input352; multiscale0.75/1/1.25 rounded to256/352/448,
AdamW5e-5, weight_decay1e-4, gradient norm clip0.5, lr halved before epochs15,30;
exactly100 epochs. Image bilinear, masks nearest-neighbor. No spatial flips,
rotation or cropping because captions contain positions. Caption generation
cost remains additional to segmentation inference. All loss weights/schedules
are experimental defaults, not optimized hyperparameters.

Training reads held-out val only for selection, never the five test image/mask
sets. Before Stage2 the visual baseline's val score is saved as epoch0 best.pth
with `inference_mode=visual`. A trained text checkpoint replaces best.pth only
if its val Dice is higher. Thus if no text checkpoint improves val, **auto test
will explicitly use visual mode**, not silently claim text benefits. last.pth
always stores the trained text path. This is a single global fallback, not an
oracle per-test-image choice. It protects validation selection, **not test
performance**. Output reports mode and epoch.

`run.json`, `history.jsonl`, last.pth and best.pth are saved. Use fresh folders;
there is no resume option yet. Visualization/initialization runs and adapter
training are separate experiments; report both stages and their training cost.

## Prediction and diagnostics

```bash
python Test_reliable_text.py \
  --checkpoint ./model_pth/reliable_adapter_seed42/best.pth \
  --text_cache /mnt/d/HSNet/vlm_attrs/clip_tokens.pt \
  --test_path ./dataset/TestDataset \
  --output ./result_map/reliable_auto
```

`--mode auto` default follows the validation-selected mode; `--mode visual`,
`--mode candidate` and `--mode final` explicitly export the three diagnostic
paths. Compare these with the SAME existing six-metric evaluator on all five
sets. No test result may be used to retune the gate or choose weights. Historical
per-image sigmoid/minmax export is retained; `--no_minmax` at training consistently
disables it for validation and export. Compare only identical protocols.

Useful fresh-run ablations: utility_weight0 (gate has segmentation gradients
but no utility supervision), align_weight0, shuffle_probability0. Full gate
versus ungated candidate is an inference comparison. Incorrect/templated text
may still limit gains; do not treat these controls as proof of novelty.

## Verification limits

```bash
python check_reliable_text.py
```

Checks actual random-initialized HSNet at352/448, exact native baseline parity
(MSP on/off), empty/disabled bypass, padded NaN isolation, finite adapter
backpropagation, frozen visual weights and BN buffers, utility-selector and
correction gradients, all-invalid skip, and strict checkpoint transfer.
Synthetic Stage1→Stage2→checkpoint→PNG smoke tests are also run locally.
Real CLIP/PVT pretrained weights, your current local medical dataset, CUDA
training and six-metric accuracy are not validated here. No guarantee of
recovering or exceeding HSNet's reported numbers.

## Attribution and research scope

Region/text supervision is motivated by CRIS(CVPR2022); visual-preserving
language residuals have precedents including LAVT(CVPR2022). CLIP tokens use
Radford et al.(2021); the baseline is baiboat/HSNet. Candidate-specific utility
supervision is the hypothesis to evaluate, not a verified first-of-its-kind
claim. C remains the original decoder, not a renamed novel contribution.
