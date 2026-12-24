"""Train on both sides. Select epoch, decoder and cutoff using validation subjects only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.farwall import FarWall, objective, decode
from src.pyramid import Pyramid


def signature(cache):
    h=hashlib.sha256()
    for name in ('index.json','image.npy','mask.npy'):
        with (cache/name).open('rb') as f:
            h.update(hashlib.file_digest(f,'sha256').digest())
    return h.hexdigest()


def augment(x,y):
    flip = torch.rand((len(x),1,1),device=x.device)<.5
    x,y = [torch.where(flip,t.flip(2),t) for t in (x,y)]
    # Small vertical shifts, with no wraparound near the target.
    shift = int(torch.randint(-8,9,()).item())
    x,y = x.roll(shift,1), y.roll(shift,1)
    if shift:
        pad = slice(0,shift) if shift>0 else slice(shift,None)
        x[:,pad]=0
        y[:,pad]=255
    gain, offset, gamma = torch.rand((3,len(x),1,1),device=x.device)
    x = x.pow(.8+.4*gamma)*(.8+.4*gain)+.12*(offset-.5)
    return (x+.015*torch.randn_like(x)).clamp(0,1), y


@torch.no_grad()
def validate(model, images, masks, idx, rows, batch):
    model.eval()
    scores=[]
    options=[(mode,cut) for mode in ('raw','band') for cut in (.3,.4,.5,.6,.7)]
    for ids in idx.split(batch):
        logits=model(images[ids,None].float()/255.)
        target=masks[ids]
        valid=target!=255
        truth=(target>=127)&valid
        measures=[]
        for mode in ('raw','band'):
            p=decode(logits,mode)
            for _,cut in options[:5]:
                pred=(p>=cut)&valid
                measures.append(2*(pred&truth).sum((1,2))/(pred.sum((1,2))+truth.sum((1,2))).clamp_min(1))
        scores.append(torch.stack(measures,1))
    grouped={}
    for i,values in zip(idx.tolist(),torch.cat(scores).cpu().numpy()):
        grouped.setdefault(rows[i]['subject'],[]).append(values)
    means=np.mean([np.mean(a,axis=0) for a in grouped.values()],axis=0)
    best=int(means.argmax())
    return dict(score=float(means[best]),mode=options[best][0],cut=options[best][1],
                raw_half=float(means[2]))


def pilot_cases(path,rows):
    assigned={r['case']:r for r in rows}
    with path.open(encoding='utf-8-sig') as f:
        records=list(csv.DictReader(f))
    ids={r['case_id'] for r in records}
    if len(ids)!=len(records):
        raise ValueError('Duplicate pilot case')
    for r in records:
        scan=assigned.get(r['case_id'])
        if not scan or scan['split']!=r['split'] or scan['subject']!=r['subject_id']:
            raise ValueError('Pilot and full partitions disagree')
    return ids


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device=torch.device(args.device)
    meta=json.loads((args.cache/'index.json').read_text())
    rows=meta['rows']
    subjects={}
    for r in rows:
        if subjects.setdefault(r['subject'],r['split'])!=r['split']:
            raise ValueError('Subject leakage')
    subset=pilot_cases(args.pilot_split,rows) if args.pilot_split else None
    def indices(part):
        return torch.tensor([i for i,r in enumerate(rows) if r['split']==part and
                             (subset is None or r['case'] in subset)],device=device)
    tr,va=indices('train'),indices('val')
    if not len(tr) or not len(va):
        raise ValueError('Missing partition')
    digest=signature(args.cache)
    images,masks=[torch.from_numpy(np.load(args.cache/(name+'.npy'))).to(device) for name in ('image','mask')]
    pyramid=getattr(args,'pyramid',False)
    model=(Pyramid() if pyramid else FarWall()).to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0001)
    best=-1.
    start=0
    config=dict(digest=digest,batch=args.batch,epochs=args.epochs,origin=meta['origin'])
    if pyramid:
        config.update(architecture='pyramid',archive=meta['archive'])
    if subset is not None:
        config['pilot_digest']=hashlib.sha256(args.pilot_split.read_bytes()).hexdigest()
    if args.resume:
        ck=torch.load(args.out/'last.pt',map_location='cpu',weights_only=True)
        if ck['config']!=config:
            raise ValueError('Cache or training settings changed')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        schedule.load_state_dict(ck['scheduler'])
        start,best=ck['epoch'],ck['best']
    else:
        args.out.mkdir(parents=True,exist_ok=False)
    print(device,torch.__version__,config,flush=True)
    for epoch in range(start+1,args.epochs+1):
        t=time.monotonic()
        torch.manual_seed(42+epoch)
        model.train()
        losses=[]
        for ids in tr[torch.randperm(len(tr),device=device)].split(args.batch):
            x,y=augment(images[ids].float()/255.,masks[ids])
            opt.zero_grad(set_to_none=True)
            logits=model(x[:,None])
            loss=objective(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        metrics=validate(model,images,masks,va,rows,args.batch)
        record=dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**metrics,
                    seconds=round(time.monotonic()-t,2),device=str(device))
        print(json.dumps(record),flush=True)
        state=dict(model=model.state_dict(),config=config,**record)
        if metrics['score']>best:
            best=metrics['score']
            torch.save(state,args.out/'best.tmp')
            (args.out/'best.tmp').replace(args.out/'best.pt')
        torch.save(dict(**state,optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                        best=best),args.out/'last.tmp')
        (args.out/'last.tmp').replace(args.out/'last.pt')
        with (args.out/'epochs.jsonl').open('a') as f:
            print(json.dumps(record),file=f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--pyramid',action='store_true',help='Train the full-frame feature pyramid')
    p.add_argument('--pilot-split',type=Path,help='Restrict training and validation to the pilot cases')
    train(p.parse_args())
