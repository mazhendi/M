"""Two separate runs: visual HSNet baseline, then frozen-baseline text adapter."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.nn import functional as F
from lib.reliable_text import ReliableTextHSNet, structure_per_sample, adapter_loss
from utils.text_polyp_data import TextPolypDataset
from Train_text import assert_disjoint, probability


def predict(model,batch,device,visual_only=False,shuffle_probability=0):
    if visual_only:
        return model(batch['image'].to(device))
    tokens,valid = batch['tokens'].to(device),batch['token_valid'].to(device)
    present = batch['text_valid'].to(device)
    # Shuffle nonempty rows only; missingness stays unchanged. A shuffled
    # caption is not automatically labeled incorrect: utility is measured.
    ids = present.nonzero(as_tuple=True)[0]
    if ids.numel()>1 and torch.rand(()) < shuffle_probability:
        source = ids.roll(1)
        tokens=tokens.clone(); valid=valid.clone()
        tokens[ids]=tokens[source]; valid[ids]=valid[source]
    return model(batch['image'].to(device),tokens,valid,present)


@torch.no_grad()
def validate(model,data,device,mode='final',minmax=True):
    model.eval(); scores=[]
    for batch in DataLoader(data,batch_size=1):
        out=predict(model,batch,device,visual_only=mode=='visual')
        i=int(batch['index'][0])
        with Image.open(data.masks[data.images[i].stem]) as gt:
            mask=torch.from_numpy(np.asarray(gt.convert('L')).copy()).float().to(device)/255
        pred=probability(out[mode],mask.shape,minmax)[0,0]
        scores.append(float((2*(pred*mask).sum()+1)/(pred.sum()+mask.sum()+1)))
    return sum(scores)/len(scores)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['visual','adapter'],required=True)
    p.add_argument('--train_path',required=True); p.add_argument('--val_path',required=True)
    p.add_argument('--text_cache',required=True)
    p.add_argument('--pretrained',help='Flat PVTv2-B2 initialization for visual stage')
    p.add_argument('--visual_checkpoint',help='Trained original-topology HSNet checkpoint for adapter stage')
    p.add_argument('--save_path',required=True)
    p.add_argument('--train_dataset',default='TrainDataset'); p.add_argument('--val_dataset',default='ValDataset')
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batchsize',type=int,default=8)
    p.add_argument('--size',type=int,default=352); p.add_argument('--width',type=int,default=128)
    p.add_argument('--lr',type=float,default=5e-5); p.add_argument('--weight_decay',type=float,default=1e-4)
    p.add_argument('--text_dropout',type=float,default=.2)
    p.add_argument('--shuffle_probability',type=float,default=.5)
    p.add_argument('--align_weight',type=float,default=.1); p.add_argument('--utility_weight',type=float,default=.1)
    p.add_argument('--candidate_weight',type=float,default=.5); p.add_argument('--utility_temperature',type=float,default=.05)
    p.add_argument('--msp',action='store_true',help='Explicit original MSP reference; default is NO MSP')
    p.add_argument('--no_minmax',action='store_true')
    p.add_argument('--scales',type=float,nargs='+',default=[.75,1,1.25])
    p.add_argument('--workers',type=int,default=4); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    if args.stage=='visual' and not args.pretrained:
        p.error('visual stage requires --pretrained')
    if args.stage=='adapter' and not args.visual_checkpoint:
        p.error('adapter stage requires --visual_checkpoint; do not adapt a random visual network')
    if args.epochs<1 or args.batchsize<1 or args.size%32 or min(args.scales)<=0:
        p.error('Check positive epochs/batch/scales and size divisible by32')
    if min(round(args.size*r/32)*32 for r in args.scales)<64:
        p.error('All scales must be at least64 for original HSNet decoder')
    if not 0<=args.shuffle_probability<=1 or args.utility_temperature<=0:
        p.error('Invalid corruption probability or utility temperature')
    destination=Path(args.save_path)
    if (destination/'run.json').exists():
        p.error('Use a fresh --save_path for each run')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    cache=torch.load(args.text_cache,map_location='cpu',weights_only=True)
    train=TextPolypDataset(args.train_path,'train',args.train_dataset,cache,args.size,args.stage=='visual')
    val=TextPolypDataset(args.val_path,'val',args.val_dataset,cache,args.size,args.stage=='visual')
    assert_disjoint(train,val)
    config={'text_dim':cache['text_dim'],'width':args.width,'msp':args.msp,
            'freeze_visual':args.stage=='adapter','text_dropout':args.text_dropout}
    model=ReliableTextHSNet(pretrained=args.pretrained if args.stage=='visual' else None,**config).to(args.device)
    if args.stage=='adapter':
        model.load_visual(args.visual_checkpoint)
    else:
        for name,param in model.named_parameters(): param.requires_grad_(name.startswith('visual.'))
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    loader=DataLoader(train,batch_size=args.batchsize,shuffle=True,num_workers=args.workers)
    run=dict(vars(args),config=config,train_count=len(train),val_count=len(val),
             cache_sha256=hashlib.sha256(Path(args.text_cache).read_bytes()).hexdigest(),
             visual_checkpoint_sha256=hashlib.sha256(Path(args.visual_checkpoint).read_bytes()).hexdigest() if args.visual_checkpoint else None)
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'run.json').write_text(json.dumps(run,indent=2))
    if args.stage=='adapter':
        # Fallback is evaluated ON VALIDATION only, never selected on final tests.
        baseline=validate(model,val,args.device,'visual',not args.no_minmax)
        print(f'Frozen visual baseline val Dice: {baseline:.6f}',flush=True)
        best=baseline
        torch.save({'model':model.state_dict(),'config':config,'run':run,'epoch':0,
                    'best_val_dice':best,'inference_mode':'visual'},destination/'best.pth')
    else:
        baseline=None;best=-1
    for epoch in range(1,args.epochs+1):
        if epoch in (15,30):
            for group in optimizer.param_groups: group['lr']*=.5
        model.train();total=0;updates=0;gates=[]
        for original in loader:
            for rate in args.scales:
                size=round(args.size*rate/32)*32
                batch=dict(original)
                batch['image']=F.interpolate(original['image'],(size,size),mode='bilinear',align_corners=False)
                mask=F.interpolate(original['mask'],(size,size),mode='nearest').to(args.device)
                optimizer.zero_grad(set_to_none=True)
                out=predict(model,batch,args.device,args.stage=='visual',args.shuffle_probability if args.stage=='adapter' else 0)
                if args.stage=='visual':
                    loss=sum(structure_per_sample(z,mask).mean() for z in out['visual_heads'])
                else:
                    loss,stats=adapter_loss(out,mask,args.align_weight,args.utility_weight,args.candidate_weight,args.utility_temperature)
                    if loss is None: continue
                    gates.append(stats['gate'])
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),.5)
                optimizer.step();total+=float(loss.detach());updates+=1
        mode='visual' if args.stage=='visual' else 'final'
        score=validate(model,val,args.device,mode,not args.no_minmax)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':config,'run':run,
               'epoch':epoch,'best_val_dice':max(best,score),'inference_mode':mode}
        torch.save(state,destination/'last.pth')
        if score>best:
            best=score;torch.save(state,destination/'best.pth')
        row={'epoch':epoch,'loss':total/max(updates,1),'updates':updates,'val_dice':score,
             'best_val_dice':best,'frozen_visual_val':baseline,'mean_train_gate':sum(gates)/max(len(gates),1)}
        with (destination/'history.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__': main()
