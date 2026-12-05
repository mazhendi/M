"""Operator checks plus REAL official Hiera graph; no encoder mocks.

CPU default uses untrained official Hiera-B+ architecture, not pretrained weights.
Pass --sam2_checkpoint for real pretrained loading, --cuda for GPU checks.
"""
import argparse
import io
import torch
from torch import nn
from torch.nn import functional as F
from lib.dual_sam import LocalAdapter,CrossEncoderInteraction,DetailReconstruction,DualSAM

parser=argparse.ArgumentParser()
parser.add_argument('--cuda',action='store_true')
parser.add_argument('--sam2_checkpoint',default=None)
args=parser.parse_args()
torch.manual_seed(42);torch.set_num_threads(2)

# A preserves shape and starts as a small additive perturbation.
a=LocalAdapter(16)
x=torch.randn(2,16,9,13,requires_grad=True)
y=a(x);assert y.shape==x.shape
assert (y-x).square().mean().sqrt()<.01
y.square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())

# B: independent direct attention over ONE padded window, with padded keys removed.
b=CrossEncoderInteraction(12,8,dim=16,heads=4,window=7)
g=torch.randn(2,12,3,5,requires_grad=True);l=torch.randn(2,8,3,5,requires_grad=True)
y=b(g,l)
gp=b.gproj(g);lp=b.lproj(l)
gt=gp.flatten(2).transpose(1,2);lt=lp.flatten(2).transpose(1,2)
q=b.q(b.gnorm(gt));ln=b.lnorm(lt);k=b.k(ln);v=b.v(ln)
def heads(t):return t.reshape(2,15,4,4).transpose(1,2)
context=F.scaled_dot_product_attention(heads(q),heads(k),heads(v))
context=b.out(context.transpose(1,2).reshape(2,15,16)).transpose(1,2).reshape(2,16,3,5)
z=gp+context;z=z+b.ffn(b.norm2(z))
expected=b.fuse(torch.cat((z,lp),1))
torch.testing.assert_close(y,expected,atol=1e-6,rtol=1e-5)
y.square().mean().backward()
assert g.grad.abs().sum()>0 and l.grad.abs().sum()>0
for h,w in ((1,1),(7,7),(9,13)):
 z=torch.randn(2,16,h,w)
 tokens,shape=b.partition(z)
 torch.testing.assert_close(b.unpartition(tokens,shape),z)
 out=b(torch.randn(2,12,h,w),torch.randn(2,8,h,w))
 assert out.shape==(2,16,h,w) and torch.isfinite(out).all()
print('PASS A and B: residual gradients, window layout and padded-key attention equivalence')

# C has a true coarse-logit bypass. Zeroing the last head must yield resized Pc.
c=DetailReconstruction(16,8,dim=8)
d=torch.randn(2,16,5,7,requires_grad=True);detail=torch.randn(2,8,10,14,requires_grad=True)
pc=torch.randn(2,1,5,7,requires_grad=True)
c(d,detail,pc).square().mean().backward()
assert all(z.grad is not None and z.grad.abs().sum()>0 for z in (d,detail,pc))
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in c.parameters())
with torch.no_grad():
 c.head.weight.zero_();c.head.bias.zero_()
 torch.testing.assert_close(c(d,detail,pc),F.interpolate(pc,size=(10,14),mode='bilinear',align_corners=False))
print('PASS C input/parameter gradients and exact additive coarse bypass')

device='cuda' if args.cuda else 'cpu'
if args.cuda and not torch.cuda.is_available():raise RuntimeError('--cuda requires GPU')
model=DualSAM(checkpoint=args.sam2_checkpoint,dim=128).to(device).train()
assert not model.global_encoder.trunk.training
for i in model.global_encoder.trunk.stage_ends:
 assert model.global_encoder.trunk.blocks[i].adapter.training
frozen=[p for n,p in model.global_encoder.named_parameters() if '.adapter.' not in n]
assert frozen and all(not p.requires_grad for p in frozen)
x=torch.randn(2,3,64,96,device=device)
out=model(x)
assert len(out)==2 and all(z.shape==(2,1,64,96) for z in out)
target=torch.rand_like(out[0])
(F.binary_cross_entropy_with_logits(out[0],target)+.4*F.binary_cross_entropy_with_logits(out[1],target)).backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
assert all(p.grad is None for p in frozen)
for i in model.global_encoder.trunk.stage_ends:
 assert model.global_encoder.trunk.blocks[i].adapter.scale.grad.abs().sum()>0
print('PASS REAL official Hiera-B+ two-output backward, frozen backbone and all A gradients')
model.eval()
with torch.no_grad():
 for size in (352,448):
  outputs=model(torch.randn(1,3,size,size,device=device))
  assert all(z.shape==(1,1,size,size) and torch.isfinite(z).all() for z in outputs)
# Strict model state reload; no random/missing weights are silently accepted.
state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
model.load_state_dict(state,strict=True)
assert sum(1 for m in model.modules() if isinstance(m,CrossEncoderInteraction))==2
print('PASS REAL Hiera 352/448 graph forward, two B instances and strict state reload')
print('Parameters:',sum(p.numel() for p in model.parameters()),'trainable:',sum(p.numel() for p in model.parameters() if p.requires_grad))
print('Pretrained checkpoint loaded:',bool(args.sam2_checkpoint),'device:',device)
print('NOT VERIFIED: training accuracy, batch16 capacity, AMP, target GPU speed')
