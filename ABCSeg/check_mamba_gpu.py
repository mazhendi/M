"""Required local CUDA acceptance test; never substitutes or mocks official Mamba."""
import argparse
import copy
import importlib.metadata
import torch
from abcseg.models import ABCSeg
from abcseg.models.mamba_b import MambaB
from abcseg.engine import loss_fn


def main():
    p=argparse.ArgumentParser();p.add_argument('--amp',action='store_true');p.add_argument('--topology',choices=['legacy','adjacent'],default='adjacent');args=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit('CUDA required: run in your working GPU/WSL environment')
    torch.manual_seed(42);model=ABCSeg(b_type='mamba',topology=args.topology).cuda().train()
    assert len(model.b)==(3 if args.topology=='adjacent' else 2) and all(isinstance(m,MambaB) for m in model.b)
    seen={}
    for i,module in enumerate(model.b):
        module.register_forward_hook(lambda m,ins,out,i=i:seen.update({i:out.shape[-2:]}))
    image=torch.randn(2,3,64,64,device='cuda');mask=torch.rand(2,1,64,64,device='cuda').round()
    with torch.autocast('cuda',enabled=args.amp):outputs=model(image);loss=loss_fn(outputs,mask)
    loss.backward();torch.cuda.synchronize()
    assert seen==({0:(4,4),1:(8,8),2:(16,16)} if args.topology=='adjacent' else {0:(4,4),1:(8,8)})
    for name,param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(),name
    for i,module in enumerate(model.b):
        assert any(p.grad.abs().sum()>0 for p in module.mamba.parameters()),i
    model.eval();deployed=copy.deepcopy(model).switch_to_deploy()
    restored=ABCSeg(deploy=True,b_type='mamba',topology=args.topology).cuda();restored.load_state_dict(deployed.state_dict(),strict=True);restored.eval()
    with torch.inference_mode():
        for size in (352,448):
            image=torch.randn(1,3,size,size,device='cuda')
            for a,b in zip(model(image),restored(image)):
                assert a.shape==(1,1,size,size) and torch.isfinite(a).all()
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    print('PASS official CUDA Mamba forward/backward, all B locations, 352/448 outputs, C folding/reload')
    print(dict(mamba_ssm=importlib.metadata.version('mamba-ssm'),torch=str(torch.__version__),
               device=torch.cuda.get_device_name(),amp=args.amp,parameters=sum(p.numel() for p in model.parameters())))


if __name__=='__main__':main()
