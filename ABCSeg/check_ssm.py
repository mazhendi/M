"""Acceptance check for actual pairwise LTI-SSM, including full input sizes."""
import argparse
import torch
from abcseg.models import ABCSeg
from abcseg.engine import loss_fn


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--amp',action='store_true')
    args=p.parse_args();torch.set_num_threads(args.threads);torch.manual_seed(42)
    device=torch.device(args.device)
    model=ABCSeg(b_type='ssm',topology='pairwise').to(device).train()
    x=torch.randn(2,3,64,96,device=device);gt=torch.randint(0,2,(2,1,64,96),device=device).float()
    with torch.autocast(device.type,enabled=args.amp):loss=loss_fn(model(x),gt)
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    model.zero_grad(set_to_none=True);model.eval()
    with torch.inference_mode():
        for size in (256,352,448):
            x=torch.randn(1,3,size,size,device=device)
            with torch.autocast(device.type,enabled=args.amp):outputs=model(x)
            for y in outputs:assert y.shape==(1,1,size,size) and torch.isfinite(y).all()
    print(dict(status='PASS',topology='pairwise',b_type='ssm',device=str(device),amp=args.amp,
               parameters=sum(p.numel() for p in model.parameters())))

if __name__=='__main__':main()
