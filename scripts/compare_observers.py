"""Locked, participant-paired native-grid comparison against the previous release."""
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
from scripts.compare_interfaces import aggregate
from scripts.prepare_full import read
from scripts.score_full import overlap
from scripts.train_interfaces import indices
from src.engine import write_csv
from src.interfaces import rasterize
from src.observers import load_reader, predict_offsets, refine


def compare(args):
    torch.set_num_threads(4)
    meta=json.loads((args.cache/'index.json').read_text())
    run=json.loads((args.previous/'run.json').read_text())
    if not (meta['archive']==digest(args.archive)==run['archive'] and
            meta['baseline_sha256']==run['refined'] and meta['origin']==run['origin']):
        raise ValueError('Previous scores use different inputs')
    rows=meta['rows']
    ids=indices(rows,'test')
    with (args.previous/'per_scan.csv').open(encoding='utf8') as f:
        prior=list(csv.DictReader(f))
    scores={r['case']:r for r in prior}
    if len(prior)!=len(ids) or set(scores)!={rows[i]['case'] for i in ids}:
        raise ValueError('Unpaired test scans')
    inputs,baseline=[np.load(args.cache/(key+'.npy'),mmap_mode='r')[ids] for key in ('inputs','baseline')]
    methods={'multi':args.multi,'single':args.single}
    predictions={}
    for name,path in methods.items():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if (ck['baseline']!=run['refined'] or ck['multi']!=(name=='multi')
            or ck['origin']!=run['origin'] or ck['archive']!=run['archive']):
            raise ValueError('Incompatible checkpoint')
        pred=predict_offsets(load_reader(ck),torch.from_numpy(inputs))
        predictions[name]=pred,ck['settings']
    pairs={name:[] for name in methods}
    with ZipFile(args.archive) as z:
        for j,i in enumerate(ids):
            r=rows[i]
            old=scores[r['case']]
            if old['subject']!=r['subject']:
                raise ValueError('Subject mismatch')
            _,mask,sp=read(z,meta['root'],r['case'],meta['origin'])
            h,w=mask.shape
            for name,(pred,settings) in predictions.items():
                edges=refine(baseline[j,:,:w],pred[j,:,:w],sp,**settings)
                new=overlap(rasterize(edges,h),mask)
                pairs[name].append(dict(subject=r['subject'],case=r['case'],
                    **{'previous_'+k:float(old['refined_'+k]) for k in new},
                    **{'refined_'+k:v for k,v in new.items()}))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,group in pairs.items():
        write_csv(args.out/(name+'_scans.csv'),group)
        summary=aggregate(group)
        write_csv(args.out/(name+'.csv'),summary)
        print(name,summary[0])
    ablation=[]
    for single,multi in zip(pairs['single'],pairs['multi'],strict=True):
        ablation.append(dict(subject=multi['subject'],
            **{k.replace('refined_', 'previous_'):v for k,v in single.items() if k.startswith('refined_')},
            **{k:v for k,v in multi.items() if k.startswith('refined_')}))
    write_csv(args.out/'multi_vs_single.csv',aggregate(ablation))
    (args.out/'run.json').write_text(json.dumps(dict(previous=run['refined'],archive=run['archive'],
        **{k:digest(v) for k,v in methods.items()}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    for key in ('cache','previous','multi','single','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    compare(parser.parse_args())
