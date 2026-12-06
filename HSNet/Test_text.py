"""Export final polyp predictions for the existing six-metric evaluator."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from lib.text_polyp import TextPolypNet
from utils.text_polyp_data import TextPolypDataset
from Train_text import forward_batch, probability


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--text_cache', required=True)
    p.add_argument('--test_path', required=True, help='Contains five dataset directories')
    p.add_argument('--output', default='result_map/text_abc')
    p.add_argument('--datasets', nargs='+', default=['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'])
    p.add_argument('--visual_only', action='store_true', help='Explicit text-off ablation')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cache = torch.load(args.text_cache, map_location='cpu', weights_only=True)
    if cache['text_dim'] != checkpoint['config']['text_dim']:
        raise ValueError('Cache text dimension differs from training')
    run = checkpoint['run']
    if hashlib.sha256(Path(args.text_cache).read_bytes()).hexdigest() != run['cache_sha256']:
        raise ValueError('Use the exact same text cache as training (SHA256 mismatch)')
    model = TextPolypNet(**checkpoint['config']).to(args.device)
    model.load_state_dict(checkpoint['model'], strict=True); model.eval()
    for name in args.datasets:
        data = TextPolypDataset(Path(args.test_path) / name, 'test', name, cache,
                                run['size'], args.visual_only or run['visual_only'])
        destination = Path(args.output) / name; destination.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for batch in DataLoader(data, batch_size=1):
                i = int(batch['index'][0]); image = data.images[i]
                with Image.open(data.masks[image.stem]) as gt:
                    size = (gt.height, gt.width)
                logits = forward_batch(model, batch, args.device)[0]
                pred = probability(logits, size, not run['no_minmax'])[0, 0]
                output = (pred.cpu().numpy() * 255).round().astype(np.uint8)
                Image.fromarray(output).save(destination / (image.stem + '.png'))
        print(f'{name}: {len(data)} predictions → {destination}', flush=True)


if __name__ == '__main__':
    main()
