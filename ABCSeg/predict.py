"""Batched image-only inference; preserve original image size for PNGs."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from abcseg.data import DATASETS,InferenceImages,inference_collate
from abcseg.checkpoints import load_model
from abcseg.engine import probability


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--test-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--datasets',nargs='+',default=DATASETS)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--no-minmax',action='store_true');p.add_argument('--size',type=int)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads',type=int,default=0)
    args=p.parse_args()
    if args.threads:torch.set_num_threads(args.threads)
    if args.batch_size<1 or args.workers<0:p.error('Invalid batch/workers')
    model,state=load_model(args.checkpoint,args.device);size=args.size or state['config']['size']
    if size<64 or size%32:p.error('size must be a multiple of32, at least64')
    output=Path(args.output)
    if output.exists() and any(output.iterdir()):p.error('Use a fresh prediction output folder')
    # Resolve all sets before writing to avoid missing-set partial exports.
    datasets={name:InferenceImages(Path(args.test_root)/name/'images',size) for name in args.datasets}
    for name,data in datasets.items():
        destination=output/name;destination.mkdir(parents=True,exist_ok=True)
        loader=DataLoader(data,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,
                          pin_memory=args.device.startswith('cuda'),collate_fn=inference_collate)
        with torch.inference_mode():
            for images,names,shapes in loader:
                logits=model(images.to(args.device,non_blocking=True))[0]
                for index,(stem,shape) in enumerate(zip(names,shapes)):
                    pred=probability(logits[index:index+1],shape,not args.no_minmax)[0,0]
                    array=(pred.cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
                    Image.fromarray(array).save(destination/(stem+'.png'))
        print(f'{name}: {len(data)} native-size PNGs',flush=True)
    output.mkdir(parents=True,exist_ok=True)
    (output/'prediction.json').write_text(json.dumps(dict(vars(args),epoch=state.get('epoch'),
        aggregation='main_only',deploy=state.get('deploy',False),input_size=size,quantization='round_uint8'),indent=2))


if __name__=='__main__':main()
