"""Train the high-resolution residual stage with or without auxiliary observers."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_interfaces import indices, counts
from src.observers import ObserverNet, observer_loss, predict_offsets, spread, SAMPLES, STEP


def jitter_profiles(inputs,target):
    """Simulate independent localization errors at LI and MA without moving the image."""
    n,_,w=inputs.shape
    shift=torch.randint(-4,5,(n,2))
    thickness=inputs[:,2*SAMPLES]
    delta=(shift[:,1]-shift[:,0])*STEP
    shift[thickness.amin(1)+delta<.08]=0
    positions=(torch.arange(SAMPLES)[None,None]+shift[:,:,None]).clamp(0,SAMPLES-1)
    patch=inputs[:,:2*SAMPLES].reshape(n,2,SAMPLES,w)
    sampled=patch.gather(2,positions[:,:,:,None].expand(-1,-1,-1,w))
    inputs[:,:2*SAMPLES]=sampled.reshape(n,-1,w)
    thickness.add_((shift[:,1]-shift[:,0])[:,None]*STEP)
    return inputs,target-shift[:,None,:,None]*STEP


def validate(pred,base,refs,rows):
    grouped={}
    for offset,b,r,meta in zip(pred,base,refs,rows,strict=True):
        w=meta['shape'][1]
        edges=b[:,:w]+offset[:2,:w]/meta['spacing']
        tp,p,t=counts(edges,r[:,:w])
        grouped.setdefault(meta['subject'],[]).append(2*tp/(p+t))
    return float(np.mean([np.mean(a) for a in grouped.values()]))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    meta=json.loads((args.cache/'index.json').read_text())
    rows=meta['rows']
    tr,va=indices(rows,'train'),indices(rows,'val')
    features,targets,baseline=[np.load(args.cache/(k+'.npy'),mmap_mode='r')
                               for k in ('inputs','targets','baseline')]
    x=torch.from_numpy(features[tr])
    y=torch.from_numpy(targets[tr])
    if not torch.isfinite(y[:,0]).any(2).all():
        raise ValueError('Missing primary labels')
    d=spread(y)
    val=torch.from_numpy(features[va])
    base=baseline[va]
    valrows=[rows[i] for i in va]
    ref=np.load(args.cache/'val_native.npy')
    args.out.mkdir(parents=True,exist_ok=False)
    model=ObserverNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00004)
    best=-1.
    multi=not args.single
    for epoch in range(1,args.epochs+1):
        start=time.monotonic()
        model.train()
        for ids in torch.randperm(len(x)).split(32):
            a,b,u=x[ids],y[ids],d[ids]
            if torch.rand(())<.5:
                a,b,u=a.flip(-1),b.flip(-1),u.flip(-1)
            if args.jitter:
                a,b=jitter_profiles(a,b)
            a[:,:2*SAMPLES]*=.92+.16*torch.rand(len(a),1,1)
            a[:,:2*SAMPLES]+=.025*torch.randn(len(a),1,1)
            opt.zero_grad(set_to_none=True)
            pred,uncertainty=model(a)
            loss=observer_loss(pred,uncertainty,b,u,multi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        estimates=predict_offsets(model,val)
        dice=validate(estimates,base,ref,valrows)
        record=dict(epoch=epoch,dice=dice,seconds=round(time.monotonic()-start,2))
        with (args.out/'epochs.jsonl').open('a') as f:
            print(json.dumps(record),file=f)
        print(json.dumps(record),flush=True)
        if dice>best:
            best=dice
            torch.save(dict(model=model.state_dict(),epoch=epoch,multi=multi,seed=args.seed,jitter=args.jitter,
                            baseline=meta['baseline_sha256'],archive=meta['archive'],origin=meta['origin']),
                       args.out/'best.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--single',action='store_true')
    p.add_argument('--jitter',action='store_true')
    p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    train(p.parse_args())
