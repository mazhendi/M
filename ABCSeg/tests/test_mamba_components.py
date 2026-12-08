"""CPU tests cover real local operators and direction indexing, not Mamba kernels."""
import unittest
import torch
from abcseg.models.mamba_b import Local135,GatedFFN,pack_directions,restore_directions


class MambaComponentTests(unittest.TestCase):
    def test_rectangular_direction_roundtrip(self):
        for shape in ((2,16,3,5),(1,32,7,4)):
            x=torch.arange(torch.tensor(shape).prod()).float().reshape(shape).requires_grad_()
            packed=pack_directions(x)
            torch.testing.assert_close(restore_directions(packed,*shape[-2:]),x,rtol=0,atol=0)
            restore_directions(packed,*shape[-2:]).sum().backward()
            torch.testing.assert_close(x.grad,torch.ones_like(x),rtol=0,atol=0)

    def test_legacy_checkpoint(self):
        import tempfile
        from pathlib import Path
        from abcseg.models import ABCSeg
        from abcseg.checkpoints import load_model
        with tempfile.TemporaryDirectory() as folder:
            model=ABCSeg(width=16)
            path=Path(folder)/'old.pth'
            torch.save(dict(architecture='abcseg',config=dict(width=16,size=64),model=model.state_dict()),path)
            restored,_=load_model(path)
            self.assertEqual(type(restored.b[0]).__name__,'ChannelB')

    def test_local_and_ffn(self):
        torch.set_num_threads(2)
        local=Local135(32);ffn=GatedFFN(32);seen={}
        for name in ('branch1','branch3','branch5'):
            getattr(local,name).register_forward_hook(lambda m,i,o,name=name:seen.update({name:o.shape}))
        x=torch.randn(2,32,7,11,requires_grad=True)
        y=local(x);z=y+ffn(y);z.square().mean().backward()
        self.assertEqual(z.shape,x.shape);self.assertEqual(len(seen),3)
        for module in (local,ffn):
            for name,p in module.named_parameters():self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(),name)


if __name__=='__main__':unittest.main()
