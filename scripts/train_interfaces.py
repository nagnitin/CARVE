"""Train only on development subjects. Select by native-grid validation Dice."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.interfaces import Interfaces, EdgeReader, shift_profiles, boundary_loss, boundaries


def indices(rows, part):
    assigned={}
    for r in rows:
        if assigned.setdefault(r['subject'],r['split'])!=r['split']:
            raise ValueError('Subject crosses partitions')
    return np.array([i for i,r in enumerate(rows) if r['split']==part])


def counts(bounds, reference):
    valid=np.isfinite(reference).all(0)
    a,b=np.ceil(bounds[0,valid]),np.floor(bounds[1,valid])
    t,u=reference[:,valid]
    area=np.maximum(0,b-a+1).sum()
    true=np.maximum(0,u-t+1).sum()
    intersection=np.maximum(0,np.minimum(b,u)-np.maximum(a,t)+1).sum()
    return np.array([intersection,area,true])


def summarize(predictions, ids, rows, anchor, refs):
    groups={}
    for i,offset in zip(ids,predictions,strict=True):
        r=rows[i]
        width=r['shape'][1]
        bounds=boundaries(offset,anchor[i],r['spacing'],width)
        tp,area,true=counts(bounds,refs[i,:,:width])
        groups.setdefault(r['subject'],[]).append(2*tp/(area+true))
    return float(np.mean([np.mean(x) for x in groups.values()]))


@torch.inference_mode()
def infer(model,x):
    model.eval()
    result=[]
    for v in x.split(32):
        flipped=v.flip(2)
        flipped[:,-1]*=-1
        result.append((model(v)+model(flipped).flip(2))*.5)
    return torch.cat(result).numpy()


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    meta=json.loads((args.cache/'index.json').read_text())
    rows=meta['rows']
    tr,va=indices(rows,'train'),indices(rows,'val')
    features,target,anchor,refs=[np.load(args.cache/(s+'.npy'),mmap_mode='r')
                                 for s in ('features','target','anchor','native')]
    x,y,val=[torch.from_numpy(arr[idx]) for arr,idx in ((features,tr),(target,tr),(features,va))]
    args.out.mkdir(parents=True,exist_ok=False)
    model=EdgeReader() if args.reader=='edge' else Interfaces()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00005)
    best=-1.
    for epoch in range(1,args.epochs+1):
        t=time.monotonic()
        model.train()
        for batch in torch.randperm(len(x)).split(32):
            a,b=x[batch],y[batch]
            if torch.rand(())<.5:
                a,b=a.flip(2),b.flip(2)
                a[:,-1]*=-1
            if args.reader=='edge':
                shifts=torch.randint(-4,5,(len(a),))
                a=shift_profiles(a,shifts)
                b=b-shifts[:,None,None]
            a[:,:49]*=.9+.2*torch.rand(len(a),1,1)
            a[:,:49]+=.03*torch.randn(len(a),1,1)
            opt.zero_grad(set_to_none=True)
            loss=boundary_loss(model(a),b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
        schedule.step()
        score=summarize(infer(model,val),va,rows,anchor,refs)
        record=dict(epoch=epoch,dice=score,seconds=round(time.monotonic()-t,2))
        print(json.dumps(record),flush=True)
        with (args.out/'epochs.jsonl').open('a') as f:
            print(json.dumps(record),file=f)
        if score>best:
            best=score
            torch.save(dict(model=model.state_dict(),seed=args.seed,epoch=epoch,reader=args.reader,
                            locator=meta['locator_sha256'],archive=meta['archive'],dice=best),
                       args.out/'best.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--reader',choices=['profile','edge'],default='profile')
    train(p.parse_args())
