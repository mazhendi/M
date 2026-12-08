"""Strict stem pairing; synchronized transforms; deterministic epoch augmentation."""
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torch.utils.data import Dataset

EXTENSIONS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}
DATASETS=['CVC-300','CVC-ClinicDB','Kvasir','CVC-ColonDB','ETIS-LaribPolypDB']


def file_map(folder):
    folder=Path(folder)
    if not folder.is_dir():raise FileNotFoundError(folder)
    paths=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    result={}
    for p in paths:
        if p.stem in result:raise ValueError(f'Duplicate stem {p.stem} in {folder}')
        result[p.stem]=p
    if not result:raise ValueError(f'No images in {folder}')
    return result


def pairs(root):
    images=file_map(Path(root)/'images');masks=file_map(Path(root)/'masks')
    if images.keys()!=masks.keys():
        raise ValueError(f'Missing image/mask pairs in {root}: image-only={sorted(images.keys()-masks.keys())[:8]}, mask-only={sorted(masks.keys()-images.keys())[:8]}')
    result=[]
    for stem,image in images.items():
        mask=masks[stem]
        with Image.open(image) as im,Image.open(mask) as gt:
            if im.size!=gt.size:raise ValueError(f'Image/mask shape mismatch: {image}')
        result.append((image,mask))
    return result


def mask_array(image):
    a=np.asarray(image.convert('L'),dtype=np.float32)
    return (a>(.5 if a.max()<=1 else 127.5)).astype(np.float32)


def image_tensor(image,size):
    image=image.resize((size,size),Image.Resampling.BILINEAR)
    a=np.asarray(image,dtype=np.float32).copy()/255.
    tensor=torch.from_numpy(a).permute(2,0,1)
    return (tensor-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


class PolypPairs(Dataset):
    def __init__(self,root,size=352,augment=False,seed=42):
        self.samples=pairs(root);self.size=size;self.augment=augment;self.seed=seed;self.epoch=0
    def __len__(self):return len(self.samples)
    def set_epoch(self,epoch):self.epoch=epoch
    def __getitem__(self,index):
        path,mask_path=self.samples[index]
        with Image.open(path) as im:image=im.convert('RGB')
        with Image.open(mask_path) as im:mask=im.convert('L')
        # A separate RNG per image/epoch keeps augmentation independent of workers.
        if self.augment:
            rng=random.Random(self.seed+self.epoch*len(self)+index)
            if rng.random()<.5:image=ImageOps.mirror(image);mask=ImageOps.mirror(mask)
            if rng.random()<.5:image=ImageOps.flip(image);mask=ImageOps.flip(mask)
            rotation=rng.randrange(4)
            if rotation:
                operation=(Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270)[rotation-1]
                image=image.transpose(operation);mask=mask.transpose(operation)
        image=image_tensor(image,self.size)
        mask=mask.resize((self.size,self.size),Image.Resampling.NEAREST)
        return image,torch.from_numpy(mask_array(mask))[None]


class InferenceImages(Dataset):
    """Inference needs images only, never masks."""
    def __init__(self,folder,size=352):self.images=list(file_map(folder).values());self.size=size
    def __len__(self):return len(self.images)
    def __getitem__(self,index):
        path=self.images[index]
        with Image.open(path) as im:
            image=im.convert('RGB');shape=(image.height,image.width)
        return image_tensor(image,self.size),path.stem,shape


def inference_collate(samples):
    images,names,shapes=zip(*samples)
    return torch.stack(images),names,shapes


def pixel_digest(path):
    with Image.open(path) as image:
        image=image.convert('RGB')
        return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
