"""Export unchanged visual, ungated candidate or utility-selected predictions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from lib.reliable_text import ReliableTextHSNet
from utils.text_polyp_data import TextPolypDataset
from Train_reliable_text import predict
from Train_text import probability


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--text_cache',required=True)
    p.add_argument('--test_path',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['auto','visual','candidate','final'],default='auto')
    p.add_argument('--datasets',nargs='+',default=['CVC-300','CVC-ClinicDB','Kvasir','CVC-ColonDB','ETIS-LaribPolypDB'])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);run=state['run']
    if hashlib.sha256(Path(args.text_cache).read_bytes()).hexdigest()!=run['cache_sha256']:
        raise ValueError('Text cache changed since training')
    cache=torch.load(args.text_cache,map_location='cpu',weights_only=True)
    model=ReliableTextHSNet(**state['config']).to(args.device)
    model.load_state_dict(state['model'],strict=True);model.eval()
    mode=state['inference_mode'] if args.mode=='auto' else args.mode
    print(f'Inference mode: {mode}; checkpoint epoch: {state["epoch"]}',flush=True)
    for name in args.datasets:
        data=TextPolypDataset(Path(args.test_path)/name,'test',name,cache,run['size'],mode=='visual')
        destination=Path(args.output)/name;destination.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode():
            for batch in DataLoader(data,batch_size=1):
                out=predict(model,batch,args.device,mode=='visual')
                i=int(batch['index'][0]);path=data.images[i]
                with Image.open(path) as im: size=(im.height,im.width)
                prob=probability(out[mode],size,not run['no_minmax'])[0,0]
                Image.fromarray((prob.cpu().numpy()*255).round().astype(np.uint8)).save(destination/(path.stem+'.png'))
        print(f'{name}: {len(data)} → {destination}',flush=True)


if __name__=='__main__':main()
