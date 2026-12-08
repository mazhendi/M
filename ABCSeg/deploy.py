"""Fold C's BN/conv branches and verify original vs deployed logits."""
import argparse
from pathlib import Path
import torch
from abcseg.checkpoints import load_model


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--verify-size',type=int,default=352)
    p.add_argument('--threads',type=int,default=0);args=p.parse_args()
    if args.threads:torch.set_num_threads(args.threads)
    path=Path(args.output)
    if path.exists():p.error('Output exists')
    if args.verify_size<64 or args.verify_size%32:p.error('verify-size must be a multiple of32, at least64')
    model,state=load_model(args.checkpoint,args.device)
    if state.get('deploy'):p.error('Already deployed')
    x=torch.randn(1,3,args.verify_size,args.verify_size,device=args.device)
    with torch.inference_mode():
        before=model(x);model.switch_to_deploy();after=model(x)
        errors=[float((a-b).abs().max()) for a,b in zip(before,after)]
        for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    result=dict(architecture='abcseg',deploy=True,config=state['config'],epoch=state.get('epoch'),
                model=model.cpu().state_dict(),fold_verification_max_abs=errors)
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(result,path)
    print({'saved':str(path),'max_abs_logit_difference':errors})


if __name__=='__main__':main()
