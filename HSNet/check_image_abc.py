"""Offline graph tests with random PVT weights; no accuracy claim."""
import torch
from lib.image_abc import haar_split,haar_merge,ImageABC
from Train_image_abc import structure_loss


def main():
    torch.set_num_threads(2);torch.manual_seed(21)
    for shape in ((2,3,8,10),(1,4,7,9)):
        x=torch.randn(*shape,requires_grad=True)
        bands,size=haar_split(x);restored=haar_merge(bands,size)
        assert torch.allclose(x,restored,atol=5e-7)
        restored.square().sum().backward();assert torch.allclose(x.grad,2*x,atol=2e-6)
        if shape[-1]%2==0 and shape[-2]%2==0:
            assert torch.allclose(sum(z.square().sum() for z in bands),x.square().sum(),rtol=1e-6)
    print('PASS Haar inverse/energy/gradients and odd-size padding/cropping',flush=True)
    model=ImageABC().train();seen={}
    hook=model.b[1].register_forward_hook(lambda module,inputs,output:seen.update(b2=output))
    hook2=model.aux_head.register_forward_pre_hook(lambda module,inputs:seen.update(aux=inputs[0]))
    image=torch.randn(2,3,64,64)
    outputs=model(image);assert seen['b2'] is seen['aux']
    assert all(z.shape==(2,1,64,64) for z in outputs)
    mask=torch.rand_like(outputs[0]).round()
    loss=structure_loss(outputs[0],mask)+.4*structure_loss(outputs[1],mask)
    loss.backward();assert torch.isfinite(loss)
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert model.backbone.patch_embed1.proj.weight.grad.abs().sum()>0
    for a in model.a:assert a.attention.in_proj_weight.grad.abs().sum()>0
    for b in model.b:assert b.weights[-1].weight.grad.abs().sum()>0
    assert model.c.half_stage.gate.weight.grad.abs().sum()>0
    assert model.c.full_stage.high[-1].weight.grad.abs().sum()>0
    hook.remove();hook2.remove();model.eval()
    with torch.no_grad():
        for h,w in ((352,352),(448,448),(353,355)):
            out=model(torch.randn(1,3,h,w))
            assert all(z.shape==(1,1,h,w) and torch.isfinite(z).all() for z in out)
    print('PASS real PVT352/448/odd sizes, full backward, all A/B/C gradients, aux-after-second-B',flush=True)
    for switches in ({'use_a':False},{'use_b':False},{'use_c':False},{'use_a':False,'use_b':False,'use_c':False}):
        ablated=ImageABC(width=32,**switches).eval()
        with torch.no_grad():out=ablated(image)
        assert all(z.shape==(2,1,64,64) and torch.isfinite(z).all() for z in out)
    print('PASS independent and combined ablations',flush=True)
    print('Parameters:',sum(p.numel() for p in model.parameters()),flush=True)


if __name__=='__main__':main()
