"""CPU graph/loss tests, random weights only; no medical performance claim."""
import tempfile
from pathlib import Path
import torch
from lib.reliable_text import ReliableTextHSNet,adapter_loss


def main():
    torch.set_num_threads(2);torch.manual_seed(11)
    model=ReliableTextHSNet(text_dim=16,width=32,text_dropout=0).train()
    assert not model.visual.training
    before={k:v.clone() for k,v in model.visual.state_dict().items()}
    image=torch.randn(2,3,64,64);tokens=torch.randn(2,8,16)
    valid=torch.tensor([[1,1,1,0,0,0,0,0],[0,0,0,0,0,0,0,0]],dtype=torch.bool)
    out=model(image,tokens,valid)
    with torch.no_grad(): native=model.visual(image)
    assert torch.equal(native[0],out['visual'])
    assert torch.equal(out['visual'][1],out['final'][1])
    assert torch.equal(out['candidate'][1],out['visual'][1])
    changed=tokens.clone();changed[~valid]=float('nan')
    out2=model(image,changed,valid)
    assert torch.allclose(out['final'],out2['final'])
    mask=torch.zeros(2,1,64,64);mask[:,:,15:35,20:45]=1
    loss,stats=adapter_loss(out,mask)
    assert torch.isfinite(loss);loss.backward()
    for name in ('image_projection','word_projection','region_projection','sentence_projection','attention','correction','selector'):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in getattr(model,name).parameters()),name
    assert all(p.grad is None for p in model.visual.parameters())
    assert all(torch.equal(v,before[k]) for k,v in model.visual.state_dict().items())
    assert model.selector[-1].weight.grad.abs().sum()>0
    assert model.correction[-1].weight.grad.abs().sum()>0
    empty=model(image,torch.full_like(tokens,float('nan')),valid,torch.zeros(2,dtype=torch.bool))
    assert torch.equal(empty['final'],empty['visual'])
    assert adapter_loss(empty,mask)[0] is None
    from lib.reliable_text import structure_per_sample
    assert structure_per_sample(out['visual'],mask).shape==(2,)
    model.eval()
    with torch.no_grad():
        for size in (352,448):
            result=model(torch.randn(1,3,size,size),tokens[:1],valid[:1])
            assert result['final'].shape==(1,1,size,size) and torch.isfinite(result['final']).all()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'base.pt';torch.save({'model':model.state_dict()},path)
        restored=ReliableTextHSNet(text_dim=16,width=32)
        restored.load_visual(path)
        assert all(torch.equal(v,restored.visual.state_dict()[k]) for k,v in model.visual.state_dict().items())
    msp=ReliableTextHSNet(text_dim=16,width=32,msp=True).eval()
    with torch.no_grad():
        reference=sum(msp.visual(image));result=msp(image)['visual']
    assert torch.equal(reference,result)
    print('PASS native visual parity (MSP off/on), exact missing-text bypass, padded NaN isolation')
    print('PASS finite A/B gradients, frozen visual weights/BN, selector/candidate gradients, empty-batch skip')
    print('PASS actual HSNet forward352/448, strict visual checkpoint loading')


if __name__=='__main__':main()
