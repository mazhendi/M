"""Check Polyp-PVT branch topology, both heads, summed inference and reload."""
import torch
from lib.polyp_pvt_abc import PolypPVTABC
from Train_image_abc import structure_loss


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    model=PolypPVTABC().train();seen={}
    model.backbone.register_forward_hook(lambda m,i,o:seen.update(encoder=o))
    model.a.register_forward_pre_hook(lambda m,i:seen.update(a=i[0]))
    model.b.register_forward_pre_hook(lambda m,i:seen.update(b=i))
    model.c.register_forward_pre_hook(lambda m,i:seen.update(c=i))
    model.out_region.register_forward_pre_hook(lambda m,i:seen.update(region=i[0]))
    outputs=model(torch.randn(2,3,64,64));mask=torch.rand_like(outputs[0]).round()
    assert len(outputs)==2 and all(x.shape==(2,1,64,64) for x in outputs)
    assert seen['a'] is seen['encoder'][0]
    assert all(x is y for x,y in zip(seen['b'],seen['encoder'][1:]))
    assert seen['c'][0] is seen['region']
    assert all(x.shape==(2,32,8,8) for x in seen['c'])
    torch.testing.assert_close(model.inference_logits(outputs),outputs[0]+outputs[1])
    sum(structure_loss(x,mask) for x in outputs).backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    for head in (model.out_region,model.out_guided):assert head.weight.grad.abs().sum()>0
    restored=PolypPVTABC();restored.load_state_dict(model.state_dict(),strict=True);restored.eval()
    with torch.no_grad():
        for size in (352,448):
            result=restored(torch.randn(1,3,size,size))
            assert all(x.shape==(1,1,size,size) and torch.isfinite(x).all() for x in result)
    print('PASS shallow/deep branch routing,1/8 cross-interaction,two supervised heads,sum-logit inference')
    print('PASS all parameter gradients,strict reload,352/448 shapes')
    print('Parameters:',sum(p.numel() for p in model.parameters()))


if __name__=='__main__':main()
