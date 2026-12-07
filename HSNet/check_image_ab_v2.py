"""Checks upgraded A/B, v1 compatibility and unchanged C; random weights only."""
import tempfile
from pathlib import Path
import torch
from lib.image_abc import ImageABC,MultiGranularityA,ChannelSpatialFusionB
from Train_image_abc import structure_loss


def main():
    torch.set_num_threads(2);torch.manual_seed(31)
    a=MultiGranularityA(64)
    assert a.context_tokens(torch.randn(2,64,8,9)).shape==(2,21,64)
    assert a.context_tokens(torch.randn(2,64,2,3)).shape==(2,11,64)
    assert a.context_tokens(torch.randn(2,64,1,1)).shape==(2,1,64)
    x=torch.randn(2,64,7,9,requires_grad=True);y=a(x)
    assert y.shape==x.shape
    y.square().mean().backward()
    for name,p in a.named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert a.local3[0].weight.grad.abs().sum()>0 and a.local5[0].weight.grad.abs().sum()>0
    assert all(a.scale_embedding.grad[i].abs().sum()>0 for i in range(3))
    b=ChannelSpatialFusionB(32,64,32)
    d=torch.randn(2,32,3,4,requires_grad=True);s=torch.randn(2,64,7,9,requires_grad=True)
    u=b.deep(torch.nn.functional.interpolate(d,(7,9),mode='bilinear',align_corners=False));v=b.skip(s)
    weights=b.fusion_weights(u,v)
    assert weights.shape==(2,2,32,7,9)
    assert weights.min()>=.25 and weights.max()<=.75
    assert torch.allclose(weights.sum(1),torch.ones_like(weights[:,0]),atol=1e-6)
    assert weights.var(dim=-1).max()>0  # No accidental global-only broadcast.
    b(d,s).square().mean().backward()
    assert b.spatial[-1].weight.grad.abs().sum()>0
    assert b.weights[-1].weight.grad.abs().sum()>0
    print('PASS multigrid clamping, all scale embeddings/local branches, spatially varying bounded source weights',flush=True)
    model=ImageABC(a_version='v2',b_version='v2').train();captured={}
    h=model.b[1].register_forward_hook(lambda module,inputs,output:captured.update(b2=output))
    h2=model.aux_head.register_forward_pre_hook(lambda module,inputs:captured.update(aux=inputs[0]))
    image=torch.randn(2,3,64,64);main,aux=model(image)
    assert captured['b2'] is captured['aux']
    target=torch.rand_like(main).round()
    loss=structure_loss(main,target)+.4*structure_loss(aux,target);loss.backward()
    assert torch.isfinite(loss)
    for name,p in model.named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all(),name
    h.remove();h2.remove();model.eval()
    with torch.no_grad():
        for size in ((352,352),(448,448),(353,355)):
            outputs=model(torch.randn(1,3,*size))
            assert all(z.shape==(1,1,*size) and torch.isfinite(z).all() for z in outputs)
    print('PASS v2 actual PVT352/448/odd forward, full backward and aux placement',flush=True)
    for av,bv in [('v1','v1'),('v2','v1'),('v1','v2')]:
        m=ImageABC(width=32,a_version=av,b_version=bv).eval()
        clone=ImageABC(width=32,a_version=av,b_version=bv).eval()
        clone.load_state_dict(m.state_dict(),strict=True)
        with torch.no_grad():
            assert all(torch.equal(x,y) for x,y in zip(m(image),clone(image)))
    # Legacy configs have no version keys; defaults MUST still reconstruct v1.
    old=ImageABC(width=32);assert type(old.a[0]).__name__=='ScaleEnhancementA'
    assert type(old.b[0]).__name__=='CrossScaleFusionB'
    ablated=ImageABC(width=40,a_version='v2',b_version='v2',use_a=False,use_b=False,use_c=False).eval()
    with torch.no_grad():assert ablated(image)[0].shape==(2,1,64,64)
    print('PASS legacy/default/mixed version strict reload and combined ablation',flush=True)
    print('V2 parameters:',sum(p.numel() for p in model.parameters()),flush=True)


if __name__=='__main__':main()
