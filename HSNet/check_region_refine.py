"""Check additive graph, region head location, zero init, gradients, reload."""
import torch
from lib.image_abc import ImageABC
from Train_region_refine import supervised_loss,structure_loss


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    config=dict(width=32,a_version='v2',b_version='v2',supervision='region_refine')
    model=ImageABC(**config).train();captured={}
    model.b[2].register_forward_hook(lambda m,i,o:captured.update(feature=o))
    model.aux_head.register_forward_pre_hook(lambda m,i:captured.update(region_input=i[0]))
    image=torch.randn(2,3,64,64);mask=torch.rand(2,1,64,64).round()
    final,region=model(image)
    assert captured['feature'] is captured['region_input']
    assert final.shape==region.shape==(2,1,64,64)
    assert torch.equal(final,region)
    loss=supervised_loss((final,region),mask)
    torch.testing.assert_close(loss,structure_loss(final,mask)+.4*structure_loss(region,mask))
    loss.backward()
    assert model.main_head.weight.grad.abs().sum()>0
    assert model.aux_head.weight.grad.abs().sum()>0
    assert next(model.backbone.parameters()).grad is not None
    # Zero residual head blocks C gradients on the first step only.
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5);opt.step();opt.zero_grad(set_to_none=True)
    final,region=model(image);supervised_loss((final,region),mask).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.c.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    restored=ImageABC(**config);restored.load_state_dict(model.state_dict(),strict=True)
    restored.eval()
    with torch.no_grad():
        for size in (352,448):
            outputs=restored(torch.randn(1,3,size,size))
            assert all(x.shape==(1,1,size,size) and torch.isfinite(x).all() for x in outputs)
    for mode in ('dual','four'):
        a=ImageABC(width=32,supervision=mode);b=ImageABC(width=32,supervision=mode)
        b.load_state_dict(a.state_dict(),strict=True)
    print('PASS 1/4 region attachment, exact initial identity, weighted dual loss, two-step gradients')
    print('PASS strict reload, legacy configs, full PVT forward352/448')


if __name__=='__main__':main()
