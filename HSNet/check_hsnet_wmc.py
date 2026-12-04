"""CPU A/C and layout checks; --cuda runs real complete Mamba model."""
import io
import sys
from unittest.mock import patch
import torch
from torch import nn
from lib.hsnet_wmc import haar_dwt,haar_idwt,WaveletRefinement,MambaReconstruction,ScaleAttentionPrediction
from lib.abc_progressive import FourDirectionMamba
from lib.pvt import HSNet

torch.set_num_threads(2);torch.manual_seed(59)
for shape in [(2,3,8,10),(1,4,7,9),(1,1,1,3)]:
    x=torch.randn(shape,requires_grad=True)
    bands,size=haar_dwt(x);out=haar_idwt(bands,size)
    torch.testing.assert_close(out,x,atol=1e-6,rtol=1e-5)
    out.sum().backward();torch.testing.assert_close(x.grad,torch.ones_like(x))
a=WaveletRefinement(8)
x=torch.randn(2,8,17,23)
a(x).square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
print('PASS Haar reconstruction/cropping/backward and A gradients')

# Test pixel/scale packing explicitly; no pixel mixing is allowed.
f=[torch.randn(2,c,h,w,requires_grad=True) for c,h,w in [(8,9,13),(12,5,7),(16,3,4),(20,2,2)]]
c=ScaleAttentionPrediction((8,12,16,20),dim=8,heads=2,chunk_size=17)
c.eval()
y=c(f)
aligned=[torch.nn.functional.interpolate(p(z),size=(9,13),mode='bilinear',align_corners=False) for p,z in zip(c.projections,f)]
manual=torch.stack(aligned,dim=-2).permute(0,2,4,3,1).reshape(2*9*13,4,8)
# Independent direct indexing confirms token order at one known pixel.
index=(1*9+3)*13+5
for i in range(4):torch.testing.assert_close(manual[index,i],aligned[i][1,:,3,5])
expected=c.head(c.interact(manual).mean(1).reshape(2,9,13,8).permute(0,3,1,2))
torch.testing.assert_close(y,expected,atol=1e-6,rtol=1e-5)
c.chunk_size=0
torch.testing.assert_close(c(f),y,atol=1e-6,rtol=1e-5)
y.square().mean().backward()
assert all(z.grad is not None and z.grad.abs().sum()>0 for z in f)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters())
print('PASS C scale/pixel layout, chunk equivalence and all gradients')

# Explicit test fixture only: verifies B graph/layout, NOT official Mamba.
class ScanProbe(nn.Module):
    def __init__(self,channels):
        super().__init__();self.norm=nn.LayerNorm(channels)
    def forward(self,x):return self.norm(x).cumsum(1)/x.shape[1]
def probe_init(self,channels):
    nn.Module.__init__(self);self.scan=ScanProbe(channels)
with patch.object(FourDirectionMamba,'__init__',probe_init):
    b=MambaReconstruction(16,8)
    z=b(torch.randn(2,16,5,7))
    assert z.shape==(2,8,10,14)
    z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())
    model=HSNet(pretrained=None,fusion_variant='hsnet_wmc')
    image=torch.randn(2,3,64,96)
    # Capture actual B/A/projection outputs and C inputs to check routing,
    # concatenation order and the external additive bypass independently.
    captured={};handles=[]
    def capture(name):
        def hook(module,args,output):captured[name]=(args,output)
        return hook
    dec=model.native.decoder
    for i,(bn,an) in enumerate((('hs0','hb1'),('hs1','hb2'),('hs2','hb3'))):
        for label,module in [('b',getattr(dec,bn)),('a',getattr(dec,an)),
                             ('p',dec.skip_fusions[i])]:
            handles.append(module.register_forward_hook(capture(label+str(i))))
    handles.append(model.native.prediction_fusion.register_forward_hook(capture('c')))
    out=model(image)
    features=captured['c'][0][0]
    for i in range(3):
        up=captured['b'+str(i)][1];skip=captured['a'+str(i)][1]
        projection_in=captured['p'+str(i)][0][0]
        torch.testing.assert_close(projection_in,torch.cat((up,skip),1))
        torch.testing.assert_close(features[2-i],up+captured['p'+str(i)][1])
        torch.testing.assert_close(captured['b'+str(i)][0][0],features[3-i])
    assert sum(p.numel() for p in dec.skip_fusions.parameters())==246272
    for handle in handles:handle.remove()
    print('PASS all three concat/residual skips, deep routing and C feature order')
    assert len(out)==5 and all(z.shape==(2,1,64,96) for z in out)
    target=torch.rand_like(out[0])
    losses=[nn.functional.binary_cross_entropy_with_logits(z,target) for z in out]
    (losses[0]+.25*sum(losses[1:])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for n,p in model.named_parameters() if 'hb0' not in n)
    print('PASS B + full five-head backward with EXPLICIT SCAN PROBE, NOT Mamba validation')
    model.eval()
    with torch.no_grad():
        for size in (352,448):
            outputs=model(torch.randn(1,3,size,size))
            assert all(z.shape==(1,1,size,size) and torch.isfinite(z).all() for z in outputs)
    print('PASS 352/448 graph forward using scan probe only')

# Real unmodified production modules, explicit original-HSC ablation on CPU.
control=HSNet(pretrained=None,fusion_variant='hsnet_wmc',replace_hsc=False).eval()
with torch.no_grad():out=control(torch.randn(1,3,64,96))
assert len(out)==5 and all(z.shape==(1,1,64,96) for z in out)
buf=io.BytesIO();torch.save(control.state_dict(),buf);buf.seek(0)
loaded=HSNet(pretrained=None,fusion_variant='hsnet_wmc',replace_hsc=False)
loaded.load_state_dict(torch.load(buf,weights_only=True),strict=True)
print('PASS production A/C + original-HSC control and strict checkpoint reload')
if '--cuda' in sys.argv:
    if not torch.cuda.is_available():raise RuntimeError('--cuda requires GPU')
    real=HSNet(pretrained=None,fusion_variant='hsnet_wmc').cuda().train()
    outputs=real(torch.randn(2,3,352,352,device='cuda'))
    sum(z.square().mean() for z in outputs).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for n,p in real.named_parameters() if 'hb0' not in n)
    torch.cuda.synchronize()
    print('PASS REAL official Mamba CUDA full-model forward/backward at352')
else:
    print('NOT RUN: official Mamba CUDA, target GPU speed/memory, training accuracy')

# A missing official dependency must fail rather than activate a silent fallback.
import importlib.util
if importlib.util.find_spec('mamba_ssm') is None:
    try:
        MambaReconstruction(16,8)
        raise AssertionError('Missing official Mamba should fail')
    except ImportError:
        print('PASS missing official dependency fails explicitly')
