"""Model-only latency; excludes loading/preprocessing/PNG/metric evaluation."""
import argparse
import json
import time
from pathlib import Path
import torch
from abcseg.checkpoints import load_model


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--size',type=int,default=352)
    p.add_argument('--warmup',type=int,default=20);p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--output');p.add_argument('--threads',type=int,default=0);args=p.parse_args()
    if min(args.batch_size,args.iterations)<1 or args.warmup<0:p.error('Invalid iteration/batch sizes')
    if args.size<64 or args.size%32:p.error('size must be a multiple of32, at least64')
    if args.threads:torch.set_num_threads(args.threads)
    model,state=load_model(args.checkpoint,args.device)
    x=torch.randn(args.batch_size,3,args.size,args.size,device=args.device)
    sync=lambda:torch.cuda.synchronize(args.device) if args.device.startswith('cuda') else None
    with torch.inference_mode():
        for _ in range(args.warmup):model(x)
        sync();start=time.perf_counter()
        for _ in range(args.iterations):model(x)
        sync();seconds=(time.perf_counter()-start)/args.iterations
    result=dict(batch=args.batch_size,size=args.size,batch_ms=seconds*1000,
        ms_per_image=seconds*1000/args.batch_size,images_per_second=args.batch_size/seconds,
        parameters=sum(p.numel() for p in model.parameters()),deploy=state.get('deploy',False),
        device=args.device,hardware=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else 'CPU',
        torch_version=str(torch.__version__),precision='fp32',includes_auxiliary_head=True,
        scope='model only; excludes data I/O, sigmoid/resize, saving and metrics')
    print(json.dumps(result,indent=2))
    if args.output:
        path=Path(args.output)
        if path.exists():p.error('Output exists')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
