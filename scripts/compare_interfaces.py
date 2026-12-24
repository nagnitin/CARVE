"""Evaluate the frozen refinement against the matched previous checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.prepare_full import read
from scripts.select_interfaces import combine
from scripts.train_interfaces import indices
from scripts.score_full import overlap
from src.interfaces import boundaries, rasterize
from src.engine import write_csv


def aggregate(pairs):
    metrics=('dice','iou','precision','recall','area_ratio')
    grouped={}
    for pair in pairs:
        grouped.setdefault(pair['subject'],[]).append(
            [[pair[m+'_'+k] for k in metrics] for m in ('previous','refined')])
    data=np.array([np.mean(group,axis=0) for group in grouped.values()])
    if len(data)<2 or not np.isfinite(data).all():
        raise ValueError('Incomplete scores')
    result=[]
    rng=np.random.default_rng(42)
    draws=rng.integers(len(data),size=(5000,len(data)))
    for i,k in enumerate(metrics):
        prior,refined=data[:,:,i].T
        change=refined-prior
        lo,hi=np.percentile(change[draws].mean(1),[2.5,97.5])
        result.append(dict(metric=k,subjects=len(data),scans=len(pairs),previous=prior.mean(),
                           refined=refined.mean(),difference=change.mean(),low95=lo,high95=hi,
                           higher=int((change>0).sum()),lower=int((change<0).sum())))
    return result


def compare(args):
    torch.set_num_threads(4)
    meta=json.loads((args.cache/'index.json').read_text())
    run=json.loads((args.baseline/'run.json').read_text())
    bundle=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if not (bundle['locator']==meta['locator_sha256']==run['checkpoint']
            and bundle['archive']==meta['archive']==run['archive']==digest(args.archive)
            and bundle['origin']==meta['origin']==run['origin'] and run['split']=='test'):
        raise ValueError('Incompatible locator, archive, origin or partition')
    rows=meta['rows']
    ids=indices(rows,'test')
    with (args.baseline/'scans.csv').open(encoding='utf8') as f:
        scores=[r for r in csv.DictReader(f) if r['method']=='selected']
    prior={r['case']:r for r in scores}
    if len(scores)!=len(ids) or set(prior)!={rows[i]['case'] for i in ids}:
        raise ValueError('Unpaired test scans')
    features,anchor=[np.load(args.cache/(key+'.npy'),mmap_mode='r') for key in ('features','anchor')]
    prediction=combine(bundle,torch.from_numpy(features[ids]))
    pairs=[]
    with ZipFile(args.archive) as z:
        for i,offsets in zip(ids,prediction,strict=True):
            r=rows[i]
            case=r['case']
            old=prior[case]
            if r['subject']!=old['subject']:
                raise ValueError('Unpaired participant')
            _,mask,spacing=read(z,meta['root'],case,meta['origin'])
            edges=boundaries(offsets,anchor[i],spacing,mask.shape[1])
            refined=overlap(rasterize(edges,len(mask)),mask)
            pairs.append(dict(subject=r['subject'],case=case,
                              **{'previous_'+k:float(old[k]) for k in refined},
                              **{'refined_'+k:v for k,v in refined.items()}))
    summary=aggregate(pairs)
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/'per_scan.csv',pairs)
    write_csv(args.out/'summary.csv',summary)
    (args.out/'run.json').write_text(json.dumps(dict(previous=run['checkpoint'],
        refined=digest(args.checkpoint),archive=meta['archive'],origin=meta['origin']),indent=2))
    print(summary[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    for k in ('cache','baseline','checkpoint','out'):
        p.add_argument('--'+k,type=Path,required=True)
    compare(p.parse_args())
