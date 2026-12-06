"""Image-only pairs; strict stem matching, no text dependency."""
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def files(root):
    result=sorted(p for p in Path(root).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff'})
    if not result: raise ValueError(f'No images in {root}')
    if len({p.stem for p in result})!=len(result): raise ValueError(f'Ambiguous stems: {root}')
    return result


class ImagePairs(Dataset):
    def __init__(self,root,size=352,augment=False):
        self.images=files(Path(root)/'images');masks=files(Path(root)/'masks')
        self.masks={p.stem:p for p in masks};self.size=size;self.augment=augment
        if {p.stem for p in self.images}!=set(self.masks):
            raise ValueError('Image/mask stems must match exactly')
        for image in self.images:
            with Image.open(image) as im,Image.open(self.masks[image.stem]) as gt:
                if im.size!=gt.size:raise ValueError(f'Shape mismatch: {image.name}')

    def __len__(self):return len(self.images)

    def __getitem__(self,i):
        path=self.images[i]
        with Image.open(path) as im:
            image=im.convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR)
        with Image.open(self.masks[path.stem]) as gt:
            mask=gt.convert('L').resize((self.size,self.size),Image.Resampling.NEAREST)
        if self.augment:
            if random.random()<.5:
                image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT);mask=mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random()<.5:
                image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM);mask=mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rotations=random.randrange(4)
            if rotations:
                operation=(Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270)[rotations-1]
                image=image.transpose(operation);mask=mask.transpose(operation)
        image=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255
        image=(image-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        mask=(torch.from_numpy(np.asarray(mask).copy()).float()/255)[None]
        return image,mask,i


def assert_disjoint(train,val):
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    if {digest(p) for p in train.images}&{digest(p) for p in val.images}:
        raise ValueError('Train/val contain identical image bytes')
