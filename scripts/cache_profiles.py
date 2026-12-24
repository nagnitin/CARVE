"""Construct aligned image strips and separate subpixel supervision for CUBS."""
import argparse
from pathlib import Path
import sys
import json
import io
import hashlib
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_full import read
from scripts.train_full import signature
from src.interfaces import profiles, locate, locator, STEP, WIDTH


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def cache(args):
    torch.set_num_threads(5)
    meta=json.loads((args.cache/'index.json').read_text())
    ck=torch.load(args.locator,weights_only=True,map_location='cpu')
    if digest(args.archive)!=meta['archive'] or signature(args.cache)!=ck['config']['digest']:
        raise ValueError('Archive or subject split does not match the frozen locator')
    args.out.mkdir(parents=True,exist_ok=False)
    model=locator(args.locator)
    images=np.load(args.cache/'image.npy',mmap_mode='r')
    rows=meta['rows']
    n=len(rows)
    x=np.empty((n,102,WIDTH),dtype='f')
    anchor=np.empty((n,WIDTH),dtype='f')
    ref=np.full((n,2,800),np.nan,dtype='f')
    target=np.full((n,2,WIDTH),np.nan,dtype='f')
    with ZipFile(args.archive) as z:
        for start in range(0,n,16):
            group=rows[start:start+16]
            prob=locate(model,images[start:start+len(group)].copy())
            for i,row in enumerate(group,start):
                image,mask,sp=read(z,meta['root'],row['case'],meta['origin'])
                x[i],anchor[i]=profiles(image,prob[i-start],sp)
                w=image.shape[1]
                cols=(np.arange(WIDTH)+.5)*w/WIDTH-.5
                for k,side in enumerate(('LI','MA')):
                    name=meta['root']+'SEGMENTATIONS/Manual-A1/'+row['case']+'-'+side+'.txt'
                    xy=np.loadtxt(io.BytesIO(z.read(name)))-meta['origin']
                    if xy[0,0]>xy[-1,0]:
                        xy=xy[::-1]
                    edge=np.interp(cols,*xy.T,left=np.nan,right=np.nan)
                    target[i,k]=(edge-anchor[i])*sp/STEP
                valid=(mask>=0).any(0)
                wall=mask==1
                top=wall.argmax(0)
                bottom=len(mask)-1-wall[::-1].argmax(0)
                top[~wall.any(0)]=len(mask)
                bottom[~wall.any(0)]=-1
                ref[i,0,:w]=np.where(valid,top,np.nan)
                ref[i,1,:w]=np.where(valid,bottom,np.nan)
            if start%320==0:
                print(start,n,flush=True)
    for name,data in [('features',x),('anchor',anchor),('native',ref),('target',target)]:
        np.save(args.out/(name+'.npy'),data)
    meta['locator_sha256']=digest(args.locator)
    (args.out/'index.json').write_text(json.dumps(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--locator',type=Path,default=Path('models/farwall.pt'))
    p.add_argument('--out',type=Path,required=True)
    cache(p.parse_args())
