"""CPU checks for A/C, tensor layout, and decoder integration.

CUDA Mamba cannot be validated here; use_b=False is labeled as ablation.
"""
import torch
from lib.simple_c import CrossLevelFusion
from lib.abc_progressive import DetailPreservation, ProgressiveABCDecoder

torch.manual_seed(12)
torch.set_num_threads(2)
a = DetailPreservation(16)
x = torch.randn(2, 16, 17, 23, requires_grad=True)
y = a(x)
assert y.shape == x.shape
y.square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
c = CrossLevelFusion(8, shallow_channels=12, deep_channels=16)
s = torch.randn(2, 12, 17, 23, requires_grad=True)
d = torch.randn(2, 16, 8, 11, requires_grad=True)
y = c(s, d)
assert y.shape == (2, 8, 17, 23)
y.square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters())
assert s.grad.abs().sum() > 0 and d.grad.abs().sum() > 0
# Exact structural identity at zero correction scale, including alignment.
with torch.no_grad():
    c.layer_scale.zero_()
    expected = c.shallow_proj(s) + c.deep_proj(torch.nn.functional.interpolate(d, size=(17,23), mode='bilinear', align_corners=False))
    torch.testing.assert_close(c(s,d), expected)
decoder = ProgressiveABCDecoder(8, use_b=False)
features = [torch.randn(2, ch, h, w, requires_grad=True) for ch,h,w in
            [(64,17,23),(128,9,12),(320,5,6),(512,3,3)]]
outputs = decoder(features)
assert [z.shape[-2:] for z in outputs] == [z.shape[-2:] for z in features]
sum(z.square().mean() for z in outputs).backward()
assert all(z.grad is not None and torch.isfinite(z.grad).all() for z in features)
print('PASS A/C gradients, odd rectangular alignment, residual identity, four-scale decoder (B disabled).')
# Isolate sequence restoration with a deterministic scan probe, NOT a Mamba
# replacement: this checks raster/transpose/reverse indexing on rectangles.
from lib.abc_progressive import FourDirectionMamba
class CumulativeProbe(torch.nn.Module):
    def forward(self, tokens):
        return tokens.cumsum(1)
probe = FourDirectionMamba.__new__(FourDirectionMamba)
torch.nn.Module.__init__(probe)
probe.scan = CumulativeProbe()
z = torch.arange(30.0).reshape(1, 2, 3, 5)
r = z.flatten(2)
k = z.transpose(2, 3).flatten(2)
expected = (r.cumsum(2) + r.flip(2).cumsum(2).flip(2)).reshape_as(z)
expected += (k.cumsum(2) + k.flip(2).cumsum(2).flip(2)).reshape(1, 2, 5, 3).transpose(2, 3)
torch.testing.assert_close(probe(z), expected)
print('PASS four-direction restoration indexing (deterministic probe, not official CUDA validation).')

if __name__ == '__main__':
    import sys
    if '--cuda' in sys.argv:
        from lib.pvt import HSNet
        if not torch.cuda.is_available():
            raise RuntimeError('--cuda requires a CUDA GPU')
        model = HSNet(channel=64, pretrained=None, fusion_variant='abc_progressive').cuda()
        image = torch.randn(1, 3, 352, 352, device='cuda')
        logits = model(image)
        assert len(logits) == 4 and all(x.shape == (1, 1, 352, 352) for x in logits)
        sum(x.square().mean() for x in logits).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.decoder.refiners[2:].parameters())
        torch.cuda.synchronize()
        print('PASS complete ABC including official Mamba CUDA forward/backward at 352.')
