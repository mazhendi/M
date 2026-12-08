import copy,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from abcseg.models import ABCSeg
from abcseg.models.network import RepDetail
from abcseg.engine import loss_fn
from abcseg.metrics import threshold_curves,six_metrics
from abcseg.vendor.eval_functions import Fmeasure_calu,EnhancedMeasure
from abcseg.data import PolypPairs,mask_array
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

class ProjectTests(unittest.TestCase):
    def test_graph_and_deploy(self):
        torch.manual_seed(4);model=ABCSeg().train();seen={};handles=[]
        for name in ('a','b'):
            for i,module in enumerate(getattr(model,name)):
                handles.append(module.register_forward_hook(lambda m,ins,out,name=name,i=i:seen.update({f'{name}{i}':out.shape[-2:]})))
        out=model(torch.randn(2,3,64,64));loss_fn(out,torch.rand_like(out[0]).round()).backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        self.assertEqual(seen,{'a0':(8,8),'a1':(4,4),'a2':(2,2),'b0':(4,4),'b1':(8,8)})
        for handle in handles:handle.remove()
        model.eval();deployed=copy.deepcopy(model).switch_to_deploy()
        restored=ABCSeg(deploy=True);restored.load_state_dict(deployed.state_dict(),strict=True);restored.eval()
        with torch.no_grad():
            for size in (64,352,448):
                image=torch.randn(1,3,size,size)
                for x,y in zip(model(image),restored(image)):
                    self.assertEqual(x.shape,(1,1,size,size));torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
        print('Default parameters:',sum(p.numel() for p in model.parameters()))

    def test_rep_nontrivial_bn(self):
        torch.manual_seed(3);rep=RepDetail(16)
        for _ in range(3):rep(torch.randn(2,16,9,13))
        for module in rep.modules():
            if isinstance(module,torch.nn.BatchNorm2d):
                with torch.no_grad():module.weight.uniform_(.2,1.5);module.bias.normal_()
        rep.eval();x=torch.randn(2,16,9,13);expected=rep(x);rep.switch_to_deploy()
        torch.testing.assert_close(rep(x),expected,rtol=1e-4,atol=1e-5)

    def test_metric_parity(self):
        rng=np.random.default_rng(42)
        for kind in ('random','empty','full'):
            pred=rng.integers(0,256,(17,23),dtype=np.uint8);gt=(rng.random((17,23))>.7).astype(float)
            if kind=='empty':gt[:]=0
            if kind=='full':gt[:]=1
            d,i,e=threshold_curves(pred,gt)
            for index,threshold in enumerate(np.linspace(1,0,256)):
                _,_,_,rd,_,ri=Fmeasure_calu(pred.astype(float)/255,gt,threshold)
                re=EnhancedMeasure((pred.astype(float)/255>=threshold).astype(float),gt)
                np.testing.assert_allclose([d[index],i[index],e[index]],[rd,ri,re],rtol=1e-12,atol=1e-12)
            self.assertTrue(all(np.isfinite(v) for v in six_metrics(pred,gt).values()))

    def test_full_pipeline_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rng=np.random.default_rng(2)
            for split,count in [('train',3),('test/Demo',2)]:
                for sub in ('images','masks'):(root/split/sub).mkdir(parents=True,exist_ok=True)
                for i in range(count):
                    h,w=66+i*2,70+i*3;image=rng.integers(0,255,(h,w,3),dtype=np.uint8)
                    mask=np.zeros((h,w),dtype=np.uint8);mask[10:35,20:45]=255
                    Image.fromarray(image).save(root/split/'images'/f'{i}.png');Image.fromarray(mask).save(root/split/'masks'/f'{i}.png')
            from abcseg.models.pvtv2 import pvt_v2_b2
            torch.save(pvt_v2_b2().state_dict(),root/'pvt.pth')
            cfg=json.loads((ROOT/'configs/default.json').read_text());cfg.update(train_path=str(root/'train'),
                pretrained=str(root/'pvt.pth'),output=str(root/'run'),b_type="channel",width=16,size=64,epochs=2,batch_size=2,
                workers=0,scales=[1],save_every=1,lr_milestones=[2])
            config=root/'config.json';config.write_text(json.dumps(cfg))
            def run(*args):
                r=subprocess.run([sys.executable,*args],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'),capture_output=True,text=True)
                if r.returncode:self.fail(r.stdout+'\n'+r.stderr)
            run('train.py','--config',str(config),'--device','cpu','--threads','2')
            run('train.py','--config',str(config),'--resume',str(root/'run/epoch_001.pth'),'--output',str(root/'resumed'),'--device','cpu','--threads','2')
            full=torch.load(root/'run/final.pth',weights_only=False);resumed=torch.load(root/'resumed/final.pth',weights_only=False)
            self.assertEqual(full['epoch'],2);self.assertEqual(full['optimizer']['param_groups'][0]['lr'],cfg['lr']*.5)
            for key in full['model']:torch.testing.assert_close(full['model'][key],resumed['model'][key],rtol=0,atol=0)
            self.assertFalse((root/'run/best.pth').exists())
            run('audit_data.py','--train-root',str(root/'train'),'--test-root',str(root/'test'),'--datasets','Demo','--output',str(root/'audit.json'))
            run('deploy.py','--checkpoint',str(root/'run/final.pth'),'--output',str(root/'deploy.pth'),'--verify-size','64','--threads','2')
            for checkpoint,name in [(root/'run/final.pth','pred'),(root/'deploy.pth','pred_deploy')]:
                run('predict.py','--checkpoint',str(checkpoint),'--test-root',str(root/'test'),'--datasets','Demo','--output',str(root/name),'--device','cpu','--workers','0','--threads','2')
                self.assertEqual(Image.open(root/name/'Demo/1.png').size,(73,68))
            run('evaluate.py','--pred-root',str(root/'pred'),'--test-root',str(root/'test'),'--datasets','Demo','--output',str(root/'metrics'))
            self.assertTrue((root/'metrics/summary.csv').is_file())
            run('benchmark.py','--checkpoint',str(root/'deploy.pth'),'--device','cpu','--size','64','--warmup','1','--iterations','2','--threads','2')
            data=PolypPairs(root/'train',64,True,42);data.set_epoch(1);x,y=data[0];x2,y2=data[0]
            self.assertTrue(torch.equal(x,x2) and torch.equal(y,y2));self.assertTrue(set(y.unique().tolist())<={0,1})
            np.testing.assert_array_equal(mask_array(Image.fromarray(np.array([[0,1]],dtype=np.uint8))),[[0,1]])

if __name__=='__main__':unittest.main()
