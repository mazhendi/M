"""Train only. No test/validation data are opened or used for selection."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from abcseg.models import ABCSeg
from abcseg.data import PolypPairs,pixel_digest
from abcseg.engine import seed_all,rng_state,restore_rng,loss_fn


def atomic_save(state,path):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)


def validate_config(c):
    if c['topology'] not in ('legacy','adjacent','pairwise'):raise ValueError('Invalid topology')
    if c['b_type'] not in ('channel','mamba','ssm'):raise ValueError('b_type must be channel, mamba or ssm')
    for key in ('epochs','batch_size','size','save_every'):
        if c[key]<1:raise ValueError(f'{key} must be positive')
    if c['size']<64 or c['size']%32:raise ValueError('size must be a multiple of32, at least64')
    if c['width']<16 or c['width']%16:raise ValueError('width must be a multiple of16')
    if c['workers']<0 or c['aux_weight']<0 or c['lr']<=0 or c['grad_clip']<=0:raise ValueError('Invalid optimization settings')
    if not c['scales'] or any(r<=0 or round(c['size']*r/32)*32<64 for r in c['scales']):raise ValueError('All scales must yield sizes>=64')
    if len(set(c['lr_milestones']))!=len(c['lr_milestones']) or any(x<1 for x in c['lr_milestones']):raise ValueError('Distinct positive milestones required')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/default.json');p.add_argument('--resume')
    p.add_argument('--train-path');p.add_argument('--pretrained');p.add_argument('--output')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads',type=int,default=0,help='CPU threads;0 keeps torch default')
    args=p.parse_args()
    if args.threads:torch.set_num_threads(args.threads)
    c=json.loads(Path(args.config).read_text())
    c.setdefault('topology','legacy')
    c.setdefault('b_type','channel')  # legacy configs retain their original B
    for key in ('train_path','pretrained','output'):
        value=getattr(args,key)
        if value is not None:c[key]=value
    validate_config(c);device=torch.device(args.device);seed_all(c['seed'])
    # A resume checkpoint contains pickle RNG states. Load only your own/trusted files.
    resume=torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    output=Path(c['output'])
    if not resume and output.exists() and any(output.iterdir()):raise ValueError('Use a fresh output directory')
    dataset=PolypPairs(c['train_path'],c['size'],c['augment'],c['seed'])
    manifest=[{'image':str(im.resolve()),'mask':str(gt.resolve()),'image_sha256':pixel_digest(im),
               'mask_sha256':hashlib.sha256(gt.read_bytes()).hexdigest()} for im,gt in dataset.samples]
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if resume:
        if resume.get('architecture')!='abcseg' or resume.get('deploy'):raise ValueError('Expected trainable ABCSeg checkpoint')
        for key in c:
            if key!='output' and resume['config'].get(key,{'b_type':'channel','topology':'legacy'}.get(key))!=c[key]:raise ValueError(f'Resume setting mismatch: {key}')
        if resume['data_fingerprint']!=fingerprint:raise ValueError('Training data changed since checkpoint')
    elif not c['pretrained']:raise ValueError('Provide original PVTv2-B2 pretrained weights')
    model=ABCSeg(c['width'],pretrained=None if resume else c['pretrained'],b_type=c['b_type'],topology=c['topology']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=c['amp'] and device.type=='cuda')
    generator=torch.Generator().manual_seed(c['seed']);start=1
    if resume:
        model.load_state_dict(resume['model'],strict=True);optimizer.load_state_dict(resume['optimizer'])
        scaler.load_state_dict(resume['scaler']);generator.set_state(resume['loader_rng'])
        restore_rng(resume['rng']);start=resume['epoch']+1
    history=output/'history.jsonl'
    if resume and history.exists():
        records=[json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        if records and records[-1]['epoch']!=resume['epoch']:
            raise ValueError('Resume checkpoint does not match output history; use a fresh output directory')
    if start>c['epochs']:raise ValueError('Checkpoint already completed configured training')
    loader=DataLoader(dataset,batch_size=c['batch_size'],shuffle=True,num_workers=c['workers'],
                      pin_memory=device.type=='cuda',generator=generator)
    output.mkdir(parents=True,exist_ok=True)
    run=dict(config=c,architecture='abcseg',deploy=False,supervision='main1+aux0.4' if c['aux_weight']==.4 else f"main1+aux{c['aux_weight']}",
             train_count=len(dataset),parameters=sum(x.numel() for x in model.parameters()),
             checkpoint_selection='fixed_final_epoch',device=str(device),torch_version=str(torch.__version__))
    (output/'run.json').write_text(json.dumps(run,indent=2));(output/'train_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(run,indent=2),flush=True)
    for epoch in range(start,c['epochs']+1):
        if epoch in c['lr_milestones']:
            for group in optimizer.param_groups:group['lr']*=c['lr_gamma']
        dataset.set_epoch(epoch);model.train();total=0.;steps=0;begin=time.perf_counter()
        for images,masks in loader:
            images=images.to(device,non_blocking=True);masks=masks.to(device,non_blocking=True)
            for rate in c['scales']:
                size=round(c['size']*rate/32)*32
                image=F.interpolate(images,(size,size),mode='bilinear',align_corners=False)
                mask=F.interpolate(masks,(size,size),mode='nearest')
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()):
                    outputs=model(image);loss=loss_fn(outputs,mask,c['aux_weight'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'],error_if_nonfinite=True)
                scaler.step(optimizer);scaler.update();total+=float(loss.detach());steps+=1
        state=dict(architecture='abcseg',deploy=False,config=c,model=model.state_dict(),optimizer=optimizer.state_dict(),
                   scaler=scaler.state_dict(),epoch=epoch,rng=rng_state(),loader_rng=generator.get_state(),data_fingerprint=fingerprint)
        atomic_save(state,output/'last.pth')
        if epoch%c['save_every']==0:atomic_save(state,output/f'epoch_{epoch:03d}.pth')
        if epoch==c['epochs']:atomic_save(state,output/'final.pth')
        row=dict(epoch=epoch,loss=total/steps,lr=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-begin)
        with (output/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
