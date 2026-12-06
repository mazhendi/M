"""Train latest text-guided ABC, selecting ONE checkpoint on held-out val only."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from lib.text_polyp import TextPolypNet
from utils.text_polyp_data import TextPolypDataset


def structure_loss(logits, mask):
    weight = 1 + 5 * (F.avg_pool2d(mask, 31, 1, 15) - mask).abs()
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction='none')
    bce = (weight * bce).sum((2, 3)) / weight.sum((2, 3))
    pred = logits.sigmoid()
    inter = (pred * mask * weight).sum((2, 3))
    union = ((pred + mask) * weight).sum((2, 3))
    return (bce + 1 - (inter + 1) / (union - inter + 1)).mean()


def forward_batch(model, batch, device, image=None):
    return model(batch['image'].to(device) if image is None else image,
                 batch['tokens'].to(device), batch['token_valid'].to(device),
                 batch['text_valid'].to(device))


def probability(logits, size, minmax=True):
    pred = F.interpolate(logits, size=size, mode='bilinear', align_corners=False).sigmoid()
    if minmax:
        pred = (pred - pred.amin()) / (pred.amax() - pred.amin() + 1e-8)
    return pred


@torch.no_grad()
def validate(model, dataset, device, minmax=True):
    model.eval()
    scores = []
    for batch in DataLoader(dataset, batch_size=1):
        logits = forward_batch(model, batch, device)[0]
        i = int(batch['index'][0])
        from PIL import Image
        with Image.open(dataset.masks[dataset.images[i].stem]) as im:
            gt = torch.from_numpy(np.asarray(im.convert('L')).copy()).to(device).float() / 255
        pred = probability(logits, gt.shape, minmax)[0, 0]
        scores.append(float((2 * (pred * gt).sum() + 1) / (pred.sum() + gt.sum() + 1)))
    return sum(scores) / len(scores)


def assert_disjoint(train, val):
    # Compare image contents, not filenames (which can legitimately repeat).
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    overlap = {digest(p) for p in train.images} & {digest(p) for p in val.images}
    if overlap:
        raise ValueError(f'Train/val contain {len(overlap)} byte-identical images')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train_path', required=True)
    p.add_argument('--val_path', required=True)
    p.add_argument('--text_cache', required=True)
    p.add_argument('--pretrained', required=True, help='Existing PVTv2-B2 checkpoint')
    p.add_argument('--train_dataset', default='TrainDataset')
    p.add_argument('--val_dataset', default='ValDataset')
    p.add_argument('--save_path', default='model_pth/text_abc')
    p.add_argument('--epochs', type=int, default=100, help='Exactly this many epochs')
    p.add_argument('--batchsize', type=int, default=8)
    p.add_argument('--size', type=int, default=352)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--aux_weight', type=float, default=.4)
    p.add_argument('--text_dropout', type=float, default=.2)
    p.add_argument('--disable_a', action='store_true')
    p.add_argument('--visual_only', action='store_true')
    p.add_argument('--no_minmax', action='store_true', help='Disable historical HSNet per-image prediction normalization')
    p.add_argument('--scales', nargs='+', type=float, default=[.75, 1., 1.25])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.epochs < 1 or args.batchsize < 1 or not args.scales or min(args.scales) <= 0:
        p.error('epochs, batchsize and scales must be positive')
    if min(round(args.size * s / 32) * 32 for s in args.scales) < 32:
        p.error('All resized inputs must be at least 32 pixels')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cache = torch.load(args.text_cache, map_location='cpu', weights_only=True)
    train = TextPolypDataset(args.train_path, 'train', args.train_dataset, cache, args.size, args.visual_only)
    val = TextPolypDataset(args.val_path, 'val', args.val_dataset, cache, args.size, args.visual_only)
    assert_disjoint(train, val)
    config = {'width': args.width, 'text_dim': cache['text_dim'],
              'text_dropout': args.text_dropout, 'use_a': not args.disable_a}
    model = TextPolypNet(pretrained=args.pretrained, **config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Match historical HSNet reductions BEFORE epochs 15 and 30.
    loader = DataLoader(train, batch_size=args.batchsize, shuffle=True,
                        num_workers=args.workers, pin_memory=args.device.startswith('cuda'))
    destination = Path(args.save_path)
    if (destination / 'run.json').exists():
        raise ValueError('Run directory already used; choose a new --save_path')
    destination.mkdir(parents=True, exist_ok=True)
    run = dict(vars(args), train_count=len(train), val_count=len(val), config=config,
               cache_sha256=hashlib.sha256(Path(args.text_cache).read_bytes()).hexdigest(),
               cache_csv_sha256=cache.get('csv_sha256'), cache_clip_path=cache.get('clip_path'),
               cache_disable_sha256=cache.get('disable_sha256'))
    (destination / 'run.json').write_text(json.dumps(run, indent=2), encoding='utf-8')
    print(json.dumps(run, indent=2), flush=True)
    best = -1.
    for epoch in range(1, args.epochs + 1):
        if epoch in (15, 30):
            for group in optimizer.param_groups:
                group['lr'] *= .5
        model.train(); total = 0.; steps = 0
        for batch in loader:
            for rate in args.scales:
                size = int(round(args.size * rate / 32) * 32)
                image = batch['image'].to(args.device)
                mask = batch['mask'].to(args.device)
                if image.shape[-1] != size:
                    image = F.interpolate(image, (size, size), mode='bilinear', align_corners=False)
                    mask = F.interpolate(mask, (size, size), mode='nearest')
                optimizer.zero_grad(set_to_none=True)
                main, aux = forward_batch(model, batch, args.device, image)
                loss = structure_loss(main, mask) + args.aux_weight * structure_loss(aux, mask)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                optimizer.step(); total += float(loss.detach()); steps += 1
        score = validate(model, val, args.device, not args.no_minmax)
        improved = score > best
        best = max(best, score)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch,
                 'best_val_dice': best, 'config': config, 'run': run}
        torch.save(state, destination / 'last.pth')
        if improved:
            torch.save(state, destination / 'best.pth')
        row = {'epoch': epoch, 'loss': total / steps, 'val_dice': score, 'best': best}
        with (destination / 'history.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
