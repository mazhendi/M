"""CPU six-metric evaluation; writes per-image and summary CSV with macro/weighted means."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from abcseg.data import DATASETS,file_map,mask_array
from abcseg.metrics import NAMES,six_metrics


def evaluate_pair(item):
    dataset,stem,pred_path,gt_path=item
    with Image.open(pred_path) as im:
        if im.mode!='L':raise ValueError(f'Expected grayscale8bit PNG: {pred_path}')
        pred=np.asarray(im,dtype=np.uint8)
    with Image.open(gt_path) as im:gt=mask_array(im)
    return dict(dataset=dataset,filename=stem,**six_metrics(pred,gt))


def write_csv(path,rows,fields):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pred-root',required=True);p.add_argument('--test-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--datasets',nargs='+',default=DATASETS)
    p.add_argument('--workers',type=int,default=0)
    args=p.parse_args()
    if args.workers<0:p.error('workers must be nonnegative')
    output=Path(args.output)
    if output.exists() and any(output.iterdir()):p.error('Use a fresh evaluation output folder')
    tasks=[]
    for name in args.datasets:
        preds=file_map(Path(args.pred_root)/name);gts=file_map(Path(args.test_root)/name/'masks')
        if preds.keys()!=gts.keys():raise ValueError(f'Prediction/GT stems mismatch for {name}')
        tasks.extend((name,key,str(preds[key]),str(gts[key])) for key in preds)
    if args.workers:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(evaluate_pair,tasks,chunksize=4))
    else:rows=list(map(evaluate_pair,tasks))
    summary=[]
    for name in args.datasets:
        group=[r for r in rows if r['dataset']==name]
        summary.append(dict(dataset=name,count=len(group),**{k:float(np.mean([r[k] for r in group])) for k in NAMES}))
    summary.append(dict(dataset='macro',count=len(rows),**{k:float(np.mean([r[k] for r in summary])) for k in NAMES}))
    summary.append(dict(dataset='weighted',count=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in NAMES}))
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'per_image.csv',rows,['dataset','filename',*NAMES])
    write_csv(output/'summary.csv',summary,['dataset','count',*NAMES])
    (output/'protocol.json').write_text(json.dumps(dict(thresholds=256,comparison='>=',
        prediction='uint8/255; no extra normalization',meanDic='mean over thresholds then images',
        meanIoU='mean over thresholds then images',meanEm='mean over thresholds then images; not maxEm',
        wFm='legacy weighted F beta1',Sm='legacy S measure alpha0.5',empty_gt_wFm=0),indent=2))
    for row in summary:print(row,flush=True)


if __name__=='__main__':main()
