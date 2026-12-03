"""Current A/B/C CPU checks, optional CUDA forward/backward (--cuda)."""
import io
import sys
import torch
from lib.pvt import HSNet
from lib.hsnet_abc import RegionReferencedCalibration, AxialComplementaryReconstruction, StructuralPredictionRefinement

torch.manual_seed(43)
torch.set_num_threads(2)
for module, x, shape in [
    (RegionReferencedCalibration(64), torch.randn(2,64,17,23), (2,64,17,23)),
    (AxialComplementaryReconstruction(128,64), torch.randn(2,128,5,7), (2,64,10,14)),
]:
    y=module(x)
    assert tuple(y.shape)==shape
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
print('PASS A/B rectangular shapes and all parameter gradients')
c=StructuralPredictionRefinement()
logits=[torch.randn(2,1,17,23,requires_grad=True) for _ in range(4)]
y=c(logits)
y.square().mean().backward()
assert all(z.grad is not None and z.grad.abs().sum()>0 for z in logits)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters())
with torch.no_grad():
    c.scale.zero_()
    torch.testing.assert_close(c(logits),torch.cat(logits,1).mean(1,keepdim=True))
    bypass=StructuralPredictionRefinement(enabled=False)
    torch.testing.assert_close(bypass(logits),c(logits))
print('PASS C gradients to four inputs and exact mean residual/bypass')
model=HSNet(pretrained=None,fusion_variant='hsnet_abc')
assert model.final_only and not model.coarse_fine
x=torch.randn(2,3,64,96)
outputs=model(x)
assert len(outputs)==5 and all(z.shape==(2,1,64,96) for z in outputs)
target=torch.rand(2,1,64,96)
losses=[torch.nn.functional.binary_cross_entropy_with_logits(z,target) for z in outputs]
(losses[0]+.25*sum(losses[1:])).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all()
           for name,p in model.named_parameters() if 'hb0' not in name)
print('PASS integrated five heads, weighted supervision, complete active gradients')
buffer=io.BytesIO()
torch.save(model.state_dict(),buffer)
buffer.seek(0)
restored=HSNet(pretrained=None,fusion_variant='hsnet_abc')
restored.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
model.eval();restored.eval()
with torch.no_grad():
    for a,b in zip(model(x),restored(x)):torch.testing.assert_close(a,b)
    for size in (352,448):
        outs=model(torch.randn(1,3,size,size))
        assert all(z.shape==(1,1,size,size) and torch.isfinite(z).all() for z in outs)
print('PASS strict checkpoint round-trip and full 352/448 forward')
# Original module controls keep the same five-output API and average baseline.
control=HSNet(pretrained=None,fusion_variant='hsnet_abc',replace_csa=False,replace_hsc=False,prediction_refinement=False).eval()
with torch.no_grad():
    outs=control(x)
    torch.testing.assert_close(outs[0],torch.cat(outs[1:],1).mean(1,keepdim=True))
print('PASS original-module/no-C control')
print('Parameters:',sum(p.numel() for p in model.parameters()))
if '--cuda' in sys.argv:
    if not torch.cuda.is_available():raise RuntimeError('--cuda requires a CUDA GPU')
    model.train().cuda()
    outs=model(torch.randn(2,3,352,352,device='cuda'))
    sum(z.square().mean() for z in outs).backward()
    torch.cuda.synchronize()
    print('PASS CUDA 352 forward/backward')
