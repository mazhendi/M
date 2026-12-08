"""Four-head loss, graph attachment, legacy reload, milestone checks."""
import torch
from lib.image_abc import ImageABC
from Train_image_abc import structure_loss,supervised_loss,apply_lr_milestone


def main():
    torch.set_num_threads(2);torch.manual_seed(51)
    m=ImageABC(a_version='v2',b_version='v2',supervision='four').train()
    captured={};hooks=[]
    for i in range(3):
        hooks.append(m.b[i].register_forward_hook(lambda module,inputs,output,i=i:captured.update({f'b{i}':output})))
    for name,index in [('aux_head16',0),('aux_head',1),('aux_head4',2)]:
        hooks.append(getattr(m,name).register_forward_pre_hook(lambda module,inputs,index=index:captured.update({f'head{index}':inputs[0]})))
    outputs=m(torch.randn(2,3,64,64))
    assert len(outputs)==4 and all(x.shape==(2,1,64,64) for x in outputs)
    assert all(captured[f'b{i}'] is captured[f'head{i}'] for i in range(3))
    mask=torch.rand_like(outputs[0]).round()
    loss=supervised_loss(outputs,mask)
    expected=sum(structure_loss(x,mask) for x in outputs)
    assert torch.equal(loss,expected)
    assert torch.equal(loss,supervised_loss(outputs,mask,aux_weight=999))
    loss.backward()
    for name,p in m.named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all(),name
    for head in ('main_head','aux_head16','aux_head','aux_head4'):
        assert getattr(m,head).weight.grad.abs().sum()>0
    for hook in hooks:hook.remove()
    m.eval()
    with torch.no_grad():
        for size in (352,448):
            out=m(torch.randn(1,3,size,size))
            assert len(out)==4 and all(x.shape==(1,1,size,size) and torch.isfinite(x).all() for x in out)
    old_config=dict(width=32,a_version='v2',b_version='v2')
    legacy=ImageABC(**old_config);restored=ImageABC(**old_config)
    restored.load_state_dict(legacy.state_dict(),strict=True)
    assert len(legacy(torch.randn(2,3,64,64)))==2
    p=torch.nn.Parameter(torch.ones(()));opt=torch.optim.AdamW([p],lr=5e-5)
    rates={}
    for epoch in range(1,101):
        apply_lr_milestone(opt,epoch,[15,30,60])
        if epoch in (1,14,15,29,30,59,60,100):rates[epoch]=opt.param_groups[0]['lr']
    for epoch,value in {1:5e-5,14:5e-5,15:2.5e-5,29:2.5e-5,30:1.25e-5,59:1.25e-5,60:6.25e-6,100:6.25e-6}.items():
        assert rates[epoch]==value
    print('PASS four raw logits352/448, exact unit-weight sum, all head/backbone/module gradients')
    print('PASS three auxiliary feature attachment points, legacy two-head config strict reload')
    print('PASS lr at epochs15/30/60:',rates)
    print('Parameters:',sum(p.numel() for p in m.parameters()))


if __name__=='__main__':main()
