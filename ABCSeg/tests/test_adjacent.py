"""Topology checks use real ChannelB on CPU; official Mamba is checked on CUDA separately."""
import copy
import tempfile
import unittest
from pathlib import Path
import torch
from abcseg.models import ABCSeg
from abcseg.checkpoints import load_model
from abcseg.engine import loss_fn

torch.set_num_threads(2)

class AdjacentTests(unittest.TestCase):
    def test_five_streams_backward_and_deploy(self):
        torch.manual_seed(9)
        model=ABCSeg(width=16,b_type='channel',topology='adjacent').train()
        seen={};features={};pairs={};handles=[]
        for i,m in enumerate(model.projections):
            handles.append(m.register_forward_hook(lambda m,ins,out,i=i:features.update({i:out.detach()})))
        for i,m in enumerate(model.pair_fusions):
            handles.append(m.register_forward_pre_hook(lambda m,ins,i=i:pairs.update({i:ins[0].detach()})))
        for name in ('a','b'):
            for i,m in enumerate(getattr(model,name)):
                handles.append(m.register_forward_hook(lambda m,ins,out,name=name,i=i:seen.update({f'{name}{i}':out.shape[-2:]})))
        handles.append(model.c.register_forward_pre_hook(lambda m,ins:seen.update({'c_inputs':tuple(x.shape[-2:] for x in ins)})))
        handles.append(model.aux_head.register_forward_pre_hook(lambda m,ins:seen.update({'aux':ins[0].shape[-2:]})))
        image=torch.randn(2,3,64,96)
        outputs=model(image)
        loss_fn(outputs,torch.randint(0,2,outputs[0].shape).float()).backward()
        self.assertEqual(seen,dict(a0=(16,24),a1=(8,12),a2=(4,6),b0=(4,6),b1=(8,12),b2=(16,24),c_inputs=((16,24),(16,24)),aux=(8,12)))
        for i in range(3):
            left,right=pairs[i].chunk(2,1)
            torch.testing.assert_close(left,features[i])
            torch.testing.assert_close(right,torch.nn.functional.interpolate(features[i+1],size=left.shape[-2:],mode='bilinear',align_corners=False))
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        for h in handles:h.remove()
        model.eval();deploy=copy.deepcopy(model).switch_to_deploy()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'deploy.pth'
            torch.save(dict(architecture='abcseg',deploy=True,config=dict(width=16,b_type='channel',topology='adjacent'),model=deploy.state_dict()),path)
            restored,_=load_model(path)
            with torch.inference_mode():
                for x,y in zip(model(image),restored(image)):
                    self.assertEqual(x.shape,(2,1,64,96))
                    torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)

if __name__=='__main__':unittest.main()
