"""Parallel routing/gradient checks; --cuda additionally tests real Mamba."""
import io
import sys
from unittest.mock import patch
import torch
from torch import nn
from lib.pvt import HSNet
from lib.abc_progressive import FourDirectionMamba

torch.set_num_threads(2)
torch.manual_seed(42)

class ScanProbe(nn.Module):
    def __init__(self,channels):
        super().__init__();self.norm=nn.LayerNorm(channels)
    def forward(self,x):return self.norm(x).cumsum(1)/x.shape[1]

def probe_init(self,channels):
    nn.Module.__init__(self);self.scan=ScanProbe(channels)

def check_routing(model):
    model.eval()
    features=[torch.randn(2,c,h,w,requires_grad=True) for c,h,w in
              ((64,16,24),(128,8,12),(320,4,6),(512,2,3))]
    decoded=model.native.decode_features(features)
    assert [tuple(z.shape[1:]) for z in decoded]==[
        (64,16,24),(128,8,12),(128,8,12),(320,4,6)]
    # Each post-encoder branch must depend ONLY on its own encoder output.
    for i,z in enumerate(decoded):
        grads=torch.autograd.grad(z.square().mean(),features,allow_unused=True,retain_graph=True)
        assert grads[i] is not None and grads[i].abs().sum()>0
        assert all(g is None for j,g in enumerate(grads) if j!=i)
    with torch.no_grad():
        changed=[z.detach().clone() for z in features];changed[3].add_(1)
        altered=model.native.decode_features(changed)
        for i in range(3):torch.testing.assert_close(altered[i],decoded[i])
        assert not torch.allclose(altered[3],decoded[3])
    print('PASS four independent branches, feature widths/resolutions and gradients')

with patch.object(FourDirectionMamba,'__init__',probe_init):
    model=HSNet(pretrained=None,fusion_variant='hsnet_wmc_parallel')
    check_routing(model)
    model.train()
    outputs=model(torch.randn(2,3,64,96))
    assert len(outputs)==5 and all(z.shape==(2,1,64,96) for z in outputs)
    target=torch.rand_like(outputs[0])
    losses=[nn.functional.binary_cross_entropy_with_logits(z,target) for z in outputs]
    (losses[0]+.25*sum(losses[1:])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        for size in (352,448):
            out=model(torch.randn(1,3,size,size))
            assert all(z.shape==(1,1,size,size) and torch.isfinite(z).all() for z in out)
    buf=io.BytesIO();torch.save(model.state_dict(),buf);buf.seek(0)
    reloaded=HSNet(pretrained=None,fusion_variant='hsnet_wmc_parallel').eval()
    reloaded.load_state_dict(torch.load(buf,weights_only=True),strict=True)
    x=torch.randn(1,3,64,96)
    with torch.no_grad():
        for a,b in zip(model(x),reloaded(x)):torch.testing.assert_close(a,b)
    print('PASS five-head backward, 352/448 forward and strict reload with TEST SCAN PROBE')

# No mock: real A/C plus explicit original-HSC control.
control=HSNet(pretrained=None,fusion_variant='hsnet_wmc_parallel',replace_hsc=False)
check_routing(control)
control.eval()
with torch.no_grad():
    outputs=control(torch.randn(1,3,64,96))
    assert len(outputs)==5 and all(torch.isfinite(z).all() for z in outputs)
mean_control=HSNet(pretrained=None,fusion_variant='hsnet_wmc_parallel',
                   replace_csa=False,replace_hsc=False,prediction_refinement=False).eval()
with torch.no_grad():
    out=mean_control(torch.randn(1,3,64,96))
    torch.testing.assert_close(out[0],torch.stack(out[1:]).mean(0))
print('PASS production original-HSC control and disabled-C mean-output control')
if '--cuda' in sys.argv:
    if not torch.cuda.is_available():raise RuntimeError('--cuda requires GPU')
    real=HSNet(pretrained=None,fusion_variant='hsnet_wmc_parallel').cuda().train()
    outputs=real(torch.randn(2,3,352,352,device='cuda'))
    assert all(z.shape==(2,1,352,352) and torch.isfinite(z).all() for z in outputs)
    sum(z.square().mean() for z in outputs).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in real.parameters())
    torch.cuda.synchronize()
    print('PASS REAL official Mamba CUDA forward/backward at352')
else:
    print('NOT RUN: real official Mamba CUDA, GPU speed/memory and accuracy')
