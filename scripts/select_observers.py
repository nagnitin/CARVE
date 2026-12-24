"""Choose correction strength and calibration on validation scans only."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_interfaces import indices, counts
from src.observers import load_reader, predict_offsets, refine, spread


def score(settings, base, offsets, rows, refs):
    scores={}
    for b,p,r,truth in zip(base,offsets,rows,refs,strict=True):
        width=r['shape'][1]
        edges=refine(b[:,:width],p[:,:width],r['spacing'],**settings)
        tp,area,true=counts(edges,truth[:,:width])
        scores.setdefault(r['subject'],[]).append(2*tp/(area+true))
    return float(np.mean([np.mean(s) for s in scores.values()]))


def uncertainty_report(features,target):
    observed=spread(torch.from_numpy(target)).numpy()
    report=[]
    for j,side in enumerate(('LI','MA')):
        valid=np.isfinite(observed[:,j])
        if not valid.any():
            continue
        actual=observed[:,j][valid]
        estimate=features[:,j+2][valid]
        for i,idx in enumerate(np.array_split(np.argsort(estimate),4)):
            report.append(dict(side=side,quartile=i+1,columns=len(idx),
                               predicted_mm=float(estimate[idx].mean()),
                               observed_mm=float(actual[idx].mean()),
                               mae_mm=float(np.abs(estimate[idx]-actual[idx]).mean())))
    return report


def select(args):
    torch.set_num_threads(4)
    meta=json.loads((args.cache/'index.json').read_text())
    ids=indices(meta['rows'],'val')
    rows=[meta['rows'][i] for i in ids]
    inputs,base,targets=[np.load(args.cache/(k+'.npy'),mmap_mode='r')[ids]
                         for k in ('inputs','baseline','targets')]
    refs=np.load(args.cache/'val_native.npy')
    ck=torch.load(args.model,map_location='cpu',weights_only=True)
    if ck['baseline']!=meta['baseline_sha256'] or ck['archive']!=meta['archive']:
        raise ValueError('Wrong source data')
    output=predict_offsets(load_reader(ck),torch.from_numpy(inputs))
    trials=[]
    for weight,sigma,scale in product((.25,.5,.75,1.),(0,3,7,12),(.98,1.,1.02,1.04)):
        settings=dict(weight=weight,sigma=sigma,scale=scale)
        trials.append(dict(**settings,dice=score(settings,base,output,rows,refs)))
    best=max(trials,key=lambda x:x['dice'])
    ck['settings']={k:v for k,v in best.items() if k!='dice'}
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(ck,args.out/'model.pt')
    (args.out/'selection.json').write_text(json.dumps(dict(best=best,trials=trials),indent=2))
    if ck['multi']:
        report=uncertainty_report(output,targets)
        with (args.out/'disagreement.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    print(best)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','cache','out'):
        p.add_argument('--'+k,type=Path,required=True)
    select(p.parse_args())
