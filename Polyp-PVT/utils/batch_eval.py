"""Batch inference, retaining official per-image NumPy Dice and rounding."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from utils.dataloader import test_dataset


class OfficialEvalPairs(Dataset):
    def __init__(self,image_root,gt_root,size=352):
        self.source=test_dataset(image_root,gt_root,size)
        if not self.source.images or len(self.source.images)!=len(self.source.gts):
            raise ValueError('Test image/mask counts must match and be nonzero')

    def __len__(self):return len(self.source.images)

    def __getitem__(self,index):
        image=self.source.transform(self.source.rgb_loader(self.source.images[index]))
        gt=np.asarray(self.source.binary_loader(self.source.gts[index]),np.float32)
        gt=gt/(gt.max()+1e-8)
        return image,gt


def collate_eval(samples):
    # Native mask sizes differ; never stack or resize GT masks.
    images,masks=zip(*samples)
    return torch.stack(images),masks


def official_dice(logits,gt):
    res=F.interpolate(logits,size=gt.shape,mode='bilinear',align_corners=False)
    res=res.sigmoid().cpu().numpy().squeeze()
    res=(res-res.min())/(res.max()-res.min()+1e-8)
    intersection=(res.reshape(-1)*gt.reshape(-1)).sum()
    dice=(2*intersection+1)/(res.sum()+gt.sum()+1)
    return float('{:.4f}'.format(dice))


@torch.no_grad()
def batched_test(model,image_root,gt_root,batch_size=8,workers=4):
    if batch_size<1 or workers<0:raise ValueError('Positive batch_size and nonnegative workers required')
    model.eval()
    device=next(model.parameters()).device
    dataset=OfficialEvalPairs(image_root,gt_root)
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=workers,
                      pin_memory=device.type=='cuda',collate_fn=collate_eval)
    total=0.0
    for images,masks in loader:
        p1,p2=model(images.to(device,non_blocking=True))
        logits=p1+p2
        for index,gt in enumerate(masks):total+=official_dice(logits[index:index+1],gt)
    return total/len(dataset)
