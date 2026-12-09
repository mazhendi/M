import copy
import tempfile
import unittest
from pathlib import Path
import torch
from abcseg.models import ABCSeg
from abcseg.models.ssm_b import DiagonalLTISSM,SSMB
from abcseg.checkpoints import load_model
from abcseg.engine import loss_fn

torch.set_num_threads(2)

class SSMTests(unittest.TestCase):
    def test_fft_matches_recurrence_and_gradients(self):
        torch.manual_seed(5);ssm=DiagonalLTISSM(3,4).double()
        u=torch.randn(2,11,3,dtype=torch.float64,requires_grad=True)
        actual=ssm(u);log_a,b,c=ssm.discrete_parameters(torch.float64)
        h=torch.zeros(2,3,4,dtype=torch.float64);out=[]
        for token in u.unbind(1):
            h=h*log_a.exp()+b*token[:,:,None]
            out.append((h*c).sum(-1)+ssm.direct*token)
        expected=torch.stack(out,1)
        torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-11)
        inputs=(u,*ssm.parameters())
        g1=torch.autograd.grad(actual.square().sum(),inputs,retain_graph=True)
        g2=torch.autograd.grad(expected.square().sum(),inputs)
        for x,y in zip(g1,g2):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)

    def test_lti_causality_and_long_sequence(self):
        torch.manual_seed(6);ssm=DiagonalLTISSM(4,4)
        x=torch.randn(1,13,4);y=torch.randn_like(x)
        torch.testing.assert_close(ssm(2*x-y),2*ssm(x)-ssm(y),rtol=1e-4,atol=1e-6)
        delayed=torch.cat((torch.zeros_like(x[:,:3]),x[:,:-3]),1)
        torch.testing.assert_close(ssm(delayed)[:,3:],ssm(x)[:,:-3],rtol=1e-4,atol=1e-6)
        impulse=torch.zeros_like(x);impulse[:,-1]=1
        torch.testing.assert_close(ssm(impulse)[:,:-1],torch.zeros_like(x[:,:-1]),rtol=0,atol=1e-6)
        long=torch.randn(1,12544,4,requires_grad=True)
        ssm(long).square().mean().backward()
        self.assertTrue(torch.isfinite(long.grad).all())

    def test_exact_pairing_gradients_and_reload(self):
        model=ABCSeg(width=16,b_type='ssm',topology='pairwise').train()
        self.assertEqual(len(model.b),2)
        self.assertTrue(all(isinstance(m,SSMB) and not hasattr(m,'ffn') for m in model.b))
        aout={};bargs={};bout={};cargs=[];aux=[];handles=[]
        for i,m in enumerate(model.a):
            handles.append(m.register_forward_hook(lambda m,x,y,i=i:aout.update({i:y})))
        for i,m in enumerate(model.b):
            handles.append(m.register_forward_pre_hook(lambda m,x,i=i:bargs.update({i:x})))
            handles.append(m.register_forward_hook(lambda m,x,y,i=i:bout.update({i:y})))
        handles.append(model.c.register_forward_pre_hook(lambda m,x:cargs.extend(x)))
        handles.append(model.aux_head.register_forward_pre_hook(lambda m,x:aux.append(x[0])))
        image=torch.randn(2,3,64,96);outputs=model(image)
        # Identity checks prove G23 fanout and independence of the two B paths.
        self.assertIs(bargs[0][0],aout[1]);self.assertIs(bargs[0][1],aout[0])
        self.assertIs(bargs[1][0],aout[2]);self.assertIs(bargs[1][1],aout[1])
        self.assertIs(cargs[0],bout[1]);self.assertIs(cargs[1],bout[0]);self.assertIs(aux[0],bout[1])
        self.assertEqual(bout[0].shape[-2:],(16,24));self.assertEqual(bout[1].shape[-2:],(8,12))
        loss_fn(outputs,torch.randint(0,2,outputs[0].shape).float()).backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        for h in handles:h.remove()
        model.eval();deployed=copy.deepcopy(model).switch_to_deploy()
        with tempfile.TemporaryDirectory() as d:
            for name,m,deploy in [('train',model,False),('deploy',deployed,True)]:
                path=Path(d)/(name+'.pth')
                torch.save(dict(architecture='abcseg',deploy=deploy,config=dict(width=16,b_type='ssm',topology='pairwise'),model=m.state_dict()),path)
                restored,_=load_model(path)
                with torch.inference_mode():
                    for x,y in zip(model(image),restored(image)):
                        torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)

if __name__=='__main__':unittest.main()
