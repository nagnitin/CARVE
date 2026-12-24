"""Measure native-resolution CUBS far-wall predictions on fixed subjects."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine import predict, write_csv
from src.farwall import FarWall, decode
from src.models import UNet
from scripts.prepare_full import read
from scripts.train_full import signature


def overlap(pred, mask):
    labelled = mask >= 0
    pred = pred & labelled
    truth = mask == 1
    tp = int((pred & truth).sum())
    count = int(pred.sum())
    actual = int(truth.sum())
    if not actual:
        raise ValueError('No reference wall')
    return dict(dice=2*tp/(count+actual), iou=tp/(count+actual-tp),
                precision=tp/max(1,count), recall=tp/actual, area_ratio=count/actual)


def check_pilot(path, rows, ck):
    with path.open(encoding='utf-8-sig') as f:
        pilot = list(csv.DictReader(f))
    assigned = {r['subject']:r['split'] for r in rows}
    if any(assigned.get(p['subject_id']) != p['split'] for p in pilot):
        raise ValueError('Pilot partition mismatch')
    if ck['task'] != 'cubs' or ck['cfg']['assumed_origin'] != 0:
        raise ValueError('Expected original zero-based pilot')
    return {r['case_id'] for r in pilot if r['split']=='test'}


@torch.inference_mode()
def score(args):
    torch.set_num_threads(args.threads)
    meta = json.loads((args.cache/'index.json').read_text())
    with args.archive.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['archive']:
            raise ValueError('Changed release')
    ck = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    images = np.load(args.cache/'image.npy',mmap_mode='r')
    if args.pilot_split:
        if meta['origin'] != 0:
            raise ValueError('Origin mismatch')
        check_pilot(args.pilot_split,meta['rows'],ck)
        model = UNet(2,ck['cfg']['base'])
    else:
        if ck['config']['digest'] != signature(args.cache):
            raise ValueError('Changed data cache')
        model = FarWall()
    model.load_state_dict(ck['model'])
    model.eval().to(memory_format=torch.channels_last)
    results=[]
    args.out.mkdir(parents=True,exist_ok=False)
    with ZipFile(args.archive) as z:
        for i,row in enumerate(meta['rows']):
            if row['split']!=args.split:
                continue
            image, mask, _ = read(z,meta['root'],row['case'],meta['origin'])
            if args.pilot_split:
                outputs={'pilot':predict(model,image,ck['cfg']['patch'],'cpu').argmax(0)==1}
            else:
                x=torch.from_numpy(images[i].copy()).float()[None,None]/255.
                logits=model(x)
                outputs={}
                for name, mode, cut in [('raw','raw',.5),('selected',ck['mode'],ck['cut'])]:
                    probs=decode(logits,mode)
                    native=F.interpolate(probs[:,None],size=image.shape,mode='bilinear',align_corners=False)
                    outputs[name]=native[0,0].numpy()>=cut
            for method,pred in outputs.items():
                results.append(dict(subject=row['subject'],case=row['case'],method=method,
                                    **overlap(pred,mask)))
    write_csv(args.out/'scans.csv',results)
    with args.checkpoint.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    (args.out/'run.json').write_text(json.dumps(dict(checkpoint=digest, epoch=ck['epoch'],
        archive=meta['archive'], split=args.split, origin=meta['origin'], cut=ck.get('cut',.5),
        mode=ck.get('mode','pilot')),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--pilot-split',type=Path)
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--threads',type=int,default=4)
    score(p.parse_args())
