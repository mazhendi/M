"""Image-only ABC training; held-out validation selects ONE checkpoint."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader
from lib.image_abc import ImageABC
from utils.image_abc_data import ImagePairs,assert_disjoint


def structure_loss(logits,mask):
    """Boundary-weighted BCE + soft IoU, matching HSFNet Train.py.

    Reference: https://github.com/qyl-123/HSFNet/blob/main/Train.py
    Four-head supervision sums this loss with unit weights.
    """
    weight=1+5*(F.avg_pool2d(mask,31,1,15)-mask).abs()
    bce=(weight*F.binary_cross_entropy_with_logits(logits,mask,reduction='none')).sum((2,3))/weight.sum((2,3))
    pred=logits.sigmoid();inter=(pred*mask*weight).sum((2,3));union=((pred+mask)*weight).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()


def bce_iou_loss(logits,mask):
    """Ordinary mean BCE + per-image soft IoU; no boundary pixel weights.

    IoU uses spatial sums and +1 smoothing in numerator/denominator.
    """
    bce=F.binary_cross_entropy_with_logits(logits,mask,reduction='none').mean((2,3))
    pred=logits.sigmoid()
    inter=(pred*mask).sum((2,3))
    union=(pred+mask-pred*mask).sum((2,3))
    return (bce+1-(inter+1)/(union+1)).mean()


def supervised_loss(outputs,mask,aux_weight=.4):
    """Explicit four mode uses plain BCE/IoU; restored dual uses weighted structure loss."""
    if len(outputs)==4:
        return sum(bce_iou_loss(logits,mask) for logits in outputs)
    if len(outputs)==2:
        return structure_loss(outputs[0],mask)+aux_weight*structure_loss(outputs[1],mask)
    raise ValueError("Expected two or four output heads")


def apply_lr_milestone(optimizer,epoch,milestones):
    if epoch in milestones:
        for group in optimizer.param_groups:
            group["lr"]*=.5


def probability(logits,size,minmax=True):
    pred=F.interpolate(logits,size=size,mode='bilinear',align_corners=False).sigmoid()
    if minmax:
        lo=pred.amin((-2,-1),keepdim=True);hi=pred.amax((-2,-1),keepdim=True)
        pred=(pred-lo)/(hi-lo+1e-8)
    return pred


@torch.no_grad()
def validate(model,data,device,minmax):
    model.eval();total=0
    for image,_,indices in DataLoader(data,batch_size=1):
        idx=int(indices[0])
        with Image.open(data.masks[data.images[idx].stem]) as im:
            gt=torch.from_numpy(np.asarray(im.convert('L')).copy()).float().to(device)/255
        pred=probability(model(image.to(device))[0],gt.shape,minmax)[0,0]
        total+=float((2*(pred*gt).sum()+1)/(pred.sum()+gt.sum()+1))
    return total/len(data)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train_path',required=True);p.add_argument('--val_path',required=True)
    p.add_argument('--pretrained',required=True);p.add_argument('--save_path',required=True)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--batchsize',type=int,default=8)
    p.add_argument('--size',type=int,default=352);p.add_argument('--width',type=int,default=128)
    p.add_argument('--lr',type=float,default=5e-5);p.add_argument('--weight_decay',type=float,default=1e-4)
    p.add_argument('--supervision',choices=['four','dual'],default='dual')
    p.add_argument('--aux_weight',type=float,default=.4,help='Only used for legacy dual supervision')
    p.add_argument('--lr_milestones',type=int,nargs='+',default=[15,30])
    p.add_argument('--scales',type=float,nargs='+',default=[.75,1,1.25])
    p.add_argument('--a_version',choices=['v1','v2'],default='v2')
    p.add_argument('--b_version',choices=['v1','v2'],default='v2')
    p.add_argument('--disable_a',action='store_true');p.add_argument('--disable_b',action='store_true')
    p.add_argument('--disable_c',action='store_true')
    p.add_argument('--augment',action='store_true',help='Paired flips and90-degree rotations; default off for controlled comparison')
    p.add_argument('--no_minmax',action='store_true')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    if args.epochs<1 or args.batchsize<1 or args.size<32 or args.size%32 or min(args.scales)<=0:
        p.error('Positive epochs/batch/scales; input size multiple32 required')
    if min(round(args.size*r/32)*32 for r in args.scales)<32:p.error('All scales must be at least32')
    if args.aux_weight<0:p.error('aux_weight must be nonnegative')
    if any(e<1 for e in args.lr_milestones) or len(set(args.lr_milestones))!=len(args.lr_milestones):
        p.error('lr_milestones must be distinct positive epochs')
    destination=Path(args.save_path)
    if (destination/'run.json').exists():p.error('Use a fresh save directory')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    train=ImagePairs(args.train_path,args.size,args.augment);val=ImagePairs(args.val_path,args.size)
    assert_disjoint(train,val)
    config=dict(width=args.width,use_a=not args.disable_a,use_b=not args.disable_b,use_c=not args.disable_c,
                a_version=args.a_version,b_version=args.b_version,supervision=args.supervision)
    model=ImageABC(pretrained=args.pretrained,**config).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    loader=DataLoader(train,batch_size=args.batchsize,shuffle=True,num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))
    run=dict(vars(args),loss_name=("weighted_structure" if args.supervision=="dual" else "bce_iou"),iou_smoothing=1.0,config=config,train_count=len(train),val_count=len(val),
             parameters=sum(p.numel() for p in model.parameters()))
    destination.mkdir(parents=True,exist_ok=True);(destination/'run.json').write_text(json.dumps(run,indent=2))
    print(json.dumps(run,indent=2),flush=True);best=-1
    for epoch in range(1,args.epochs+1):
        apply_lr_milestone(optimizer,epoch,args.lr_milestones)
        model.train();total=0;steps=0
        for images,masks,_ in loader:
            for rate in args.scales:
                size=round(args.size*rate/32)*32
                image=F.interpolate(images.to(args.device),(size,size),mode='bilinear',align_corners=False)
                mask=F.interpolate(masks.to(args.device),(size,size),mode='nearest')
                optimizer.zero_grad(set_to_none=True)
                outputs=model(image);loss=supervised_loss(outputs,mask,args.aux_weight)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
                total+=float(loss.detach());steps+=1
        score=validate(model,val,args.device,not args.no_minmax)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                   best_val_dice=max(best,score),config=config,run=run)
        torch.save(state,destination/'last.pth')
        if score>best:best=score;torch.save(state,destination/'best.pth')
        row=dict(epoch=epoch,loss=total/steps,val_dice=score,best_val_dice=best)
        with (destination/'history.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
