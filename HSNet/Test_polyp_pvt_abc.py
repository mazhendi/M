"""Export final image-only ABC probability maps for existing six-metric evaluator."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from lib.polyp_pvt_abc import PolypPVTABC
from utils.image_abc_data import ImagePairs
from Train_image_abc import probability


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--test_path',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--datasets',nargs='+',default=['CVC-300','CVC-ClinicDB','Kvasir','CVC-ColonDB','ETIS-LaribPolypDB'])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args();state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if state['run'].get('architecture')!='polyp_pvt_abc':raise ValueError('Expected Polyp-PVT ABC checkpoint')
    model=PolypPVTABC(**state['config']).to(args.device);model.load_state_dict(state['model'],strict=True);model.eval()
    for name in args.datasets:
        data=ImagePairs(Path(args.test_path)/name,state['run']['size'])
        destination=Path(args.output)/name;destination.mkdir(parents=True,exist_ok=True)
        with torch.inference_mode():
            for image,_,indices in DataLoader(data,batch_size=1):
                path=data.images[int(indices[0])]
                with Image.open(path) as im:size=(im.height,im.width)
                pred=probability(PolypPVTABC.inference_logits(model(image.to(args.device))),size,not state['run']['no_minmax'])[0,0]
                Image.fromarray((pred.cpu().numpy()*255).round().astype(np.uint8)).save(destination/(path.stem+'.png'))
        print(f'{name}: {len(data)} predictions → {destination}',flush=True)


if __name__=='__main__':main()
