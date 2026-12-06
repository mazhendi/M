# Text-guided polyp segmentation: latest A/B/C

This is the requested PVTv2-B2 + frozen English CLIP model. It is a new explicit
entry point (`Train_text.py`, `Test_text.py`), not any of the previous image-only
`--fusion_variant` settings. Existing experiments and their entry points remain
available. This implements the last module figure: A is **visual-conditioned
text refinement**, not the rejected sentence-conditioned channel modulation.
No pretrained accuracy, improvement, calibrated confidence, or publication
novelty is claimed. Standard CLIP, cross-attention and depthwise convolutions
must retain their appropriate attribution in a manuscript.

## Exact graph

- PVTv2-B2, all parameters fine-tuned: F1/F2/F3/F4 at 1/4,1/8,1/16,1/32;
  native channels 64/128/320/512. Decoder width c=128, four attention heads.
- Frozen `openai/clip-vit-base-patch32` text transformer: word-piece
  `last_hidden_state` (77 x 512), **not** pooled sentence embeddings and not the
  CLIP vision encoder. Actual word pieces are kept; BOS/EOS/padding excluded.
- **A once**: T0=Linear(T); V=Linear(Pool4x4(F4));
  T*=T0+Linear(Attention(Q=T0,K=V,V=V)). Text padding is zeroed after A and masked
  as keys in B. A uses raw F4, independent from the decoder seed projection.
- D4=Conv1x1(F4); **C3(D4,F3) → B3 → C2(D3,F2) → B2 → C1(D2,F1)**.
- **B**: visual Q (flattened, LayerNorm), refined text K/V, reshape and 1x1
  projection R; g=sigmoid(Conv1x1(R)); Xout=X+gamma*g*R. Gamma is channelwise,
  initialized to 1e-3. B3 and B2 have independent parameters. Gate is a learned
  modulation, not an estimate of caption correctness.
- **C**: resize deep to the exact skip shape → independent 1x1 projections U,S
  → concatenate (2c) → 1x1 (3c) → split into three c-channel groups
  → DW3/d1, DW5/d1, DW3/d3 → concatenate → 1x1 (3c→c) → add U.
  No text, attention, scale selection or extra FFN is added to C. This code
  follows the drawn operators literally (no hidden branch activation/norm).
  C3/C2/C1 have independent parameters. Exact-size resizing handles odd shapes.
- Main head on C1 output. Auxiliary head **after B2**, not before it.
  Both return raw logits resized to input resolution. Final-only inference.
- Invalid/empty/disabled/dropped text bypasses **both B blocks exactly**. All
  masked keys are never passed to an attention operation (avoids NaNs).
  Text dropout is per sample, default 0.2, training only. `--visual_only` removes
  all text influence without changing the image-side graph.

## Offline preparation

Use your existing PyTorch/CUDA environment with working torchvision and timm
(for the repository's PVT implementation). Additional text dependencies:

```bash
pip install transformers==4.51.3
```

Prepare a complete local Hugging Face snapshot of
`openai/clip-vit-base-patch32` (config, text weights, tokenizer files).
`--clip_path` is that directory; scripts use `local_files_only=True`, no network
access or upload of images. `--pretrained` is the original **flat** PVTv2-B2 state dictionary, loaded strictly except unused classification head. Training requires
this checkpoint; missing weights cause an error, not silent random training.

`texts.csv`: exactly `split,dataset,filename,text`. With the reported split:
train/TrainDataset 1305, val/ValDataset 145, test/<five dataset names> 798.
Use the **migrated** CSV: validation rows must no longer be train rows. Blank
text is valid and yields the visual-only path. Duplicate keys and missing image
keys fail. Filenames are joined on all three columns, not on filename alone.
Image/mask pairs are matched by stem and checked for shape compatibility.

```bash
cd HSNet
python cache_polyp_text.py \
  --csv /mnt/d/HSNet/vlm_attrs/texts.csv \
  --clip_path /root/models/clip-vit-base-patch32 \
  --output /mnt/d/HSNet/vlm_attrs/clip_tokens.pt --device cuda
```

Optional `--disable_csv /path/to/reviewed_disable.csv`: a fixed, reviewed list
with split,dataset,filename, applied uniformly without looking at masks. The
52-row candidate review file is **not** activated by default. Uncertain captions
are not automatically treated as invalid. Special-token masks and whole-text
validity are distinct. Captions longer than 77 CLIP tokens are truncated and
counted. CSV/disable-list hashes, token policy and CLIP path are saved in cache.
The cache contains frozen text features only, not image-dependent A outputs.
Rebuild it whenever texts, split, tokenizer or CLIP weights change.

## Training

```bash
python Train_text.py \
  --train_path ./dataset_split/TrainSubset \
  --val_path ./dataset_split/ValDataset \
  --text_cache /mnt/d/HSNet/vlm_attrs/clip_tokens.pt \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --save_path ./model_pth/text_abc_seed42 \
  --epochs 100 --batchsize 8 --seed 42
```

Defaults: AdamW lr5e-5, weight_decay1e-4, lr halved **before** epochs15,30;
352 input, rates0.75/1/1.25 rounded to multiples32 (256,352,448), one optimizer
step per rate, gradient norm clipping0.5. Main weighted BCE+weighted IoU;
auxiliary same loss with weight0.4. These are experimental defaults, not
optimized settings. `--epochs 100` means exactly100, unlike historical
`range(1,epoch)` scripts. No flipping/rotation/cropping is applied because
existing captions contain spatial descriptions; size changes keep locations.
Mask resizing uses nearest-neighbor, image resizing bilinear.

Only held-out validation Dice selects **one** best.pth for all five test sets;
last.pth is also saved. Training never reads final test images/masks (the frozen
cache may contain their text features). Train/val byte-identical image overlap
is rejected; this does not prove patient-level independence. Keep the supplied
1305/145 split fixed. `run.json` records configuration/cache SHA256;
`history.jsonl` records each epoch. Choose a new save directory for every run.

Validation follows historical HSNet continuous soft Dice and per-image minmax
prediction normalization, without rounding each image's score. `--no_minmax`
disables that normalization for both selection and final export; do not mix
protocols between models. Validation is not the final six-metric evaluation.

Ablations (separate fresh runs, same seed/protocol):
- Add `--visual_only` for the same visual decoder without text influence.
- Add `--disable_a` for projected CLIP tokens without visual refinement.
- Full A+B+C. Also compare shuffled nonempty captions with missingness kept
  fixed, using a separately generated/cache-identified control dataset.

## Final prediction and six metrics

```bash
python Test_text.py \
  --checkpoint ./model_pth/text_abc_seed42/best.pth \
  --text_cache /mnt/d/HSNet/vlm_attrs/clip_tokens.pt \
  --test_path ./dataset/TestDataset \
  --output ./result_map/text_abc_seed42
```

The exact training cache SHA256 is required at final testing, so text cannot be
silently changed after selection. Both train and test rely on per-image VLM
captions: this is image-plus-generated-text inference, with caption-generation
cost additional to segmentation. Test script exports final PNG probability maps
at original mask/image size. Feed these five output directories into your
existing six-metric evaluator (meanDic, meanIoU, wFm, Sm, meanEm, MAE). The
repository Eval.py has historical dependencies; use the same working evaluator
that produced your earlier six-metric tables. No six-metric results are fabricated.

## Checks

```bash
python check_text_polyp.py
```

Default segmentation network: **25,872,836 trainable parameters**; frozen CLIP
is external to the segmentation model and used only during cache creation.

CPU checks: real random-init PVTv2-B2 at352/448, backward through A/B/C/backbone,
auxiliary-head placement, exact invalid-text bypass including disabled NaN
caches, padding isolation, odd-size fusion, and strict CSV/image-mask pairing.
These are graph/interface checks, **not** pretrained CLIP/PVT or GPU accuracy
validation. Actual local weights, current CSV and RTX4090 are not available in
this execution environment. Review VLM caption errors before interpreting gains.

A local synthetic end-to-end smoke check also passed: randomly initialized
small CLIP text transformer saved/loaded through transformers, tokenizer/cache
creation including an empty caption, one real-PVT optimization epoch, validation
selection, best-checkpoint reload and PNG export. These fixtures are not medical
training data or actual pretrained models.
