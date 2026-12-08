from pathlib import Path
import tempfile,os
import torch
from lib.pvtv2 import pvt_v2_b2

def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as folder:
        old=os.getcwd();os.chdir(folder)
        Path('pretrained_pth').mkdir()
        torch.save(pvt_v2_b2().state_dict(),'pretrained_pth/pvt_v2_b2.pth')
        from lib.pvt import PolypPVT
        model=PolypPVT().train();out=model(torch.randn(2,3,64,64))
        assert len(out)==2 and all(x.shape==(2,1,64,64) for x in out)
        import Train
        mask=torch.rand_like(out[0]).round()
        loss=Train.structure_loss(out[0],mask)+Train.structure_loss(out[1],mask)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        reloaded=PolypPVT();reloaded.load_state_dict(model.state_dict(),strict=True);reloaded.eval()
        with torch.no_grad():
            for size in (352,448):
                o=reloaded(torch.randn(1,3,size,size));assert all(x.shape==(1,1,size,size) for x in o)
        os.chdir(old)
    print('PASS official PolypPVT constructor, original loss backward, strict state reload,352/448 outputs')

if __name__=='__main__':main()
