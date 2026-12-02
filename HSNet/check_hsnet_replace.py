"""CPU regression checks for original topology and targeted replacements."""
import torch
from unittest.mock import patch
from lib.hsnet_upstream import HSNet as UpstreamHSNet, Decoder as UpstreamDecoder
from lib.hsnet_replace import NativeHSNet, NativeReplacementDecoder, DetailContextCSA, LocalContextHSC
from lib.pvt import HSNet

torch.set_num_threads(2)
torch.manual_seed(27)
assert NativeReplacementDecoder.forward is UpstreamDecoder.forward
# Verify the original-reference implementation, including MSP, against exact
# upstream code with identical weights. No pretrained download is needed here.
reference = NativeHSNet(replace_csa=False, replace_hsc=False, msp=True).eval()
with patch('torch.load', return_value=reference.backbone.state_dict()):
    upstream = UpstreamHSNet().eval()
upstream.load_state_dict(reference.state_dict(), strict=True)
x = torch.randn(2, 3, 64, 96)
with torch.no_grad():
    expected = upstream(x)
    actual = reference(x)
for a,b in zip(actual,expected):
    torch.testing.assert_close(a,b)
print('PASS exact upstream-reference logits including MSP at 64x96')
del upstream,reference

for csa,hsc in [(False,False),(True,False),(False,True),(True,True)]:
    model = NativeHSNet(replace_csa=csa, replace_hsc=hsc, msp=False).train()
    calls = []
    handles = [getattr(model.decoder,n).register_forward_hook(
        lambda mod, inp, out, n=n: calls.append((n,tuple(inp[0].shape),tuple(out.shape))))
        for n in ['hs0','hb1','hs1','hb2','hs2','hb3']]
    logits = model(x)
    assert len(logits)==4 and all(z.shape==(2,1,64,96) for z in logits)
    sum(z.square().mean() for z in logits).backward()
    assert [z[0] for z in calls] == ['hs0','hb1','hs1','hb2','hs2','hb3']
    for module in model.decoder.modules():
        if isinstance(module,(DetailContextCSA,LocalContextHSC)):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert not any(n.startswith('dc') for n,_ in model.named_modules())
    for h in handles:h.remove()
    print('PASS CSA=',csa,'HSC=',hsc,'four heads/backward/native call order, no MSP')
    del model

wrapped = HSNet(pretrained=None, fusion_variant='hsnet_replace').eval()
assert wrapped.final_only and not wrapped.coarse_fine
with torch.no_grad():
    for side in (352,448):
        outs = wrapped(torch.randn(1,3,side,side))
        assert all(z.shape==(1,1,side,side) for z in outs)
        assert all(torch.isfinite(z).all() for z in outs)
try:
    wrapped(torch.randn(1,3,65,96))
    raise AssertionError('unaligned input should fail explicitly')
except ValueError:pass
print('PASS public HSNet entry, full 352/448 forward, final-only policy and input validation')
print('Parameters:',sum(p.numel() for p in wrapped.parameters()))
