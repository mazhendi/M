"""Compare batched evaluation against the original single-image formula."""
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from utils.dataloader import test_dataset
from utils.batch_eval import batched_test


class DemoModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.conv=torch.nn.Conv2d(3,1,1)
    def forward(self,x):
        assert not torch.is_grad_enabled()
        p=self.conv(x)
        return p,p*.3


@torch.no_grad()
def reference(model,images,masks):
    data=test_dataset(images,masks,352);total=0.
    for _ in range(data.size):
        image,gt,_=data.load_data()
        gt=np.asarray(gt,np.float32);gt/=gt.max()+1e-8
        p1,p2=model(image)
        res=F.interpolate(p1+p2,size=gt.shape,mode='bilinear',align_corners=False)
        res=res.sigmoid().cpu().numpy().squeeze()
        res=(res-res.min())/(res.max()-res.min()+1e-8)
        dice=(2*(res.reshape(-1)*gt.reshape(-1)).sum()+1)/(res.sum()+gt.sum()+1)
        total+=float('{:.4f}'.format(dice))
    return total/data.size


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,nargs="+",default=[0])
    args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        for name in ('images','masks'):(root/name).mkdir()
        for i,(h,w) in enumerate(((37,51),(48,32),(65,43))):
            image=rng.integers(0,255,(h,w,3),dtype=np.uint8)
            mask=np.zeros((h,w),dtype=np.uint8)
            if i==1:mask[:]=255
            elif i==2:mask[10:30,10:25]=255
            Image.fromarray(image).save(root/'images'/f'{i}.png')
            Image.fromarray(mask).save(root/'masks'/f'{i}.png')
        images=str(root/'images')+'/';masks=str(root/'masks')+'/'
        model=DemoModel().eval();expected=reference(model,images,masks)
        for workers in args.workers:
            for batch in (1,2,8):
                actual=batched_test(model,images,masks,batch,workers)
                assert actual==expected,(batch,workers,actual,expected)
    print('PASS official Dice parity batch1/2/8, workers',args.workers,'partial batch, mixed sizes, empty/full masks')


if __name__=='__main__':main()
