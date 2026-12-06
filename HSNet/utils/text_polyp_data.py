"""Exact (split,dataset,filename) joins; missing CSV keys fail loudly."""
import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_texts(path):
    records = {}
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'split', 'dataset', 'filename', 'text'} <= set(reader.fieldnames or []):
            raise ValueError('CSV requires split,dataset,filename,text')
        for row in reader:
            key = tuple(row[k].strip() for k in ('split', 'dataset', 'filename'))
            if key in records:
                raise ValueError(f'Duplicate text key: {key}')
            records[key] = (row['text'] or '').strip()
    return records


def image_files(root):
    files = sorted(p for p in Path(root).iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'})
    if not files:
        raise ValueError(f'No images: {root}')
    return files


class TextPolypDataset(Dataset):
    def __init__(self, root, split, dataset, cache, size=352, visual_only=False):
        self.images = image_files(Path(root) / 'images')
        self.masks = {}
        for p in image_files(Path(root) / 'masks'):
            if p.stem in self.masks:
                raise ValueError(f'Ambiguous mask stem: {p.stem}')
            self.masks[p.stem] = p
        self.keys = [(split, dataset, p.name) for p in self.images]
        self.cache = cache
        self.size = size
        self.visual_only = visual_only
        for key, image in zip(self.keys, self.images):
            if image.stem not in self.masks:
                raise ValueError(f'Missing mask for {image.name}')
            if not visual_only and key not in cache['records']:
                raise ValueError(f'Missing text cache key: {key}; regenerate after split migration')
            with Image.open(image) as im, Image.open(self.masks[image.stem]) as gt:
                if im.size != gt.size:
                    raise ValueError(f'Image/mask shape mismatch: {image.name}')

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        with Image.open(path) as im:
            im = im.convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
            image = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        image = (image - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        with Image.open(self.masks[path.stem]) as gt:
            original = torch.from_numpy(np.asarray(gt.convert('L')).copy()).float() / 255
        mask = torch.nn.functional.interpolate(original[None, None], (self.size, self.size), mode='nearest')[0]
        if self.visual_only:
            tokens = torch.zeros(self.cache['max_length'], self.cache['text_dim'])
            valid = torch.zeros(self.cache['max_length'], dtype=torch.bool)
        else:
            record = self.cache['records'][self.keys[i]]
            tokens, valid = record['tokens'].float(), record['token_valid'].bool()
        return {'image': image, 'mask': mask, 'tokens': tokens,
                'token_valid': valid, 'text_valid': valid.any(), 'index': i}
