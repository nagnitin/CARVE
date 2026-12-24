"""Select two-stage settings entirely on validation subjects, then freeze for testing."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_interfaces import indices, summarize, infer
from src.interfaces import EdgeReader, Interfaces, shift_profiles


def predictions(model, features, jitter):
    if jitter==0:
        return infer(model,features)
    estimates=[]
    for shift in (-jitter,0,jitter):
        shifted=shift_profiles(features,torch.full((len(features),),shift))
        estimates.append(infer(model,shifted)+shift)
    return np.mean(estimates,axis=0)


def component(ck):
    model=EdgeReader() if ck['reader']=='edge' else Interfaces()
    model.load_state_dict(ck['model'])
    return model.eval()


def adjust(offsets, scale):
    mid=offsets.mean(1,keepdims=True)
    return mid + scale*(offsets-mid)


def combine(bundle,features):
    values=[]
    for part in bundle['components']:
        pred=predictions(component(part),features,part['jitter'])
        values.append(pred*part['weight'])
    return adjust(sum(values),bundle['scale'])


def select(args):
    torch.set_num_threads(4)
    meta=json.loads((args.cache/'index.json').read_text())
    rows=meta['rows']
    ids=indices(rows,'val')
    feats,anchor,refs=[np.load(args.cache/(k+'.npy'),mmap_mode='r')
                       for k in ('features','anchor','native')]
    x=torch.from_numpy(feats[ids])
    parts=[]
    for path,reader in [(args.profile,'profile'),(args.edge,'edge')]:
        ck=torch.load(path,weights_only=True,map_location='cpu')
        if ck['locator']!=meta['locator_sha256'] or ck['archive']!=meta['archive']:
            raise ValueError('Checkpoint mismatch')
        if ck.get('reader','profile')!=reader:
            raise ValueError('Wrong model type')
        parts.append(dict(ck,reader=reader))
    profile=predictions(component(parts[0]),x,0)
    edge=component(parts[1])
    choices=[]
    for jitter in (0,2):
        direct=predictions(edge,x,jitter)
        for weight,scale in itertools.product((0.,.25,.5,.75,1.),(.96,1.,1.04,1.08)):
            if jitter and weight==0:
                continue
            offsets=adjust((1-weight)*profile+weight*direct,scale)
            score=summarize(offsets,ids,rows,anchor,refs)
            choices.append(dict(edge_weight=weight,jitter=jitter,scale=scale,dice=score))
    best=max(choices,key=lambda c:c['dice'])
    w=best['edge_weight']
    components=[dict(p,weight=weight,jitter=jitter) for p,weight,jitter in
                zip(parts,(1-w,w),(0,best['jitter'])) if weight>0]
    args.out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(components=components,scale=best['scale'],locator=meta['locator_sha256'],
                    archive=meta['archive'],origin=meta['origin']),args.out/'interfaces.pt')
    (args.out/'selection.json').write_text(json.dumps(dict(best=best,trials=choices),indent=2))
    print(best)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','profile','edge','out'):
        p.add_argument('--'+key,required=True,type=Path)
    select(p.parse_args())
