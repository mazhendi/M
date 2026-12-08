"""Read-only audit; never creates a validation split or moves source images."""
import argparse
import json
from pathlib import Path
from PIL import Image
import numpy as np
from abcseg.data import pairs,pixel_digest,DATASETS


def inspect(name,root):
    records=[];seen={};duplicates=[]
    for image,mask in pairs(root):
        digest=pixel_digest(image)
        if digest in seen:duplicates.append([seen[digest],str(image)])
        seen[digest]=str(image)
        with Image.open(mask) as im:
            values=np.unique(np.asarray(im.convert('L')))
            if not set(values.tolist())<={0,1,255}:raise ValueError(f'Nonbinary mask values {values[:12]}: {mask}')
        records.append(dict(dataset=name,image=str(image),mask=str(mask),pixel_sha256=digest))
    return records,duplicates


def main():
    p=argparse.ArgumentParser();p.add_argument('--train-root',required=True);p.add_argument('--test-root')
    p.add_argument('--datasets',nargs='+',default=DATASETS);p.add_argument('--output',default='data_audit.json')
    args=p.parse_args();train,duplicates=inspect('train',args.train_root);tests=[];counts={}
    if args.test_root:
        for name in args.datasets:
            rows,dups=inspect(name,Path(args.test_root)/name);tests.extend(rows);duplicates.extend(dups);counts[name]=len(rows)
    train_hash={r['pixel_sha256'] for r in train}
    overlap=[r for r in tests if r['pixel_sha256'] in train_hash]
    result=dict(train_count=len(train),test_counts=counts,train_test_pixel_overlap=overlap,
                within_dataset_duplicates=duplicates,records=train+tests)
    path=Path(args.output)
    if path.exists():p.error('Audit output already exists; use a new path')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
    if overlap or duplicates:raise SystemExit('Audit found overlaps/duplicates; inspect report')


if __name__=='__main__':main()
