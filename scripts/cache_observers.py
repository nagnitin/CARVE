"""Attach native-grid image samples and masked targets to the frozen CARVE baseline."""
import argparse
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
from src.interfaces import boundaries
from src.observers import READERS, SAMPLES, annotations, highres


def build(args):
    torch.set_num_threads(4)
    meta=json.loads((args.cache/'index.json').read_text())
    rows=meta['rows']
    indices(rows,'train')
    ck=torch.load(args.baseline,map_location='cpu',weights_only=True)
    if (ck['archive']!=digest(args.archive) or ck['archive']!=meta['archive']
        or ck['locator']!=meta['locator_sha256'] or ck['origin']!=meta['origin']):
        raise ValueError('Incompatible release or model')
    args.out.mkdir(parents=True,exist_ok=False)
    old=np.load(args.cache/'features.npy',mmap_mode='r')
    anchors=np.load(args.cache/'anchor.npy')
    n=len(rows)
    # Replicate the last input column for batching. Padded targets stay missing.
    x=np.lib.format.open_memmap(args.out/'inputs.npy',mode='w+',dtype='f',shape=(n,2*SAMPLES+4,800))
    targets=np.full((n,4,2,800),np.nan,dtype='f')
    baseline=np.zeros((n,2,800),dtype='f')
    with ZipFile(args.archive) as z:
        for start in range(0,n,64):
            predicted=combine(ck,torch.from_numpy(old[start:start+64].copy()))
            for i,offset in enumerate(predicted,start):
                row=rows[i]
                image,_,sp=read(z,meta['root'],row['case'],meta['origin'])
                w=image.shape[1]
                b=boundaries(offset,anchors[i],sp,w)
                features=highres(image,b,sp)
                x[i,:,:w]=features
                x[i,:,w:]=features[:,-1:]
                baseline[i,:,:w]=b
                # Auxiliary labels are never used or loaded for test scans.
                if row['split']!='test':
                    edges=annotations(z,meta['root'],row,meta['origin'])
                    targets[i,:,:,:w]=(edges-b)*sp
            if start%320==0:
                print(start,n,flush=True)
    x.flush()
    np.save(args.out/'baseline.npy',baseline)
    np.save(args.out/'targets.npy',targets)
    np.save(args.out/'val_native.npy',np.load(args.cache/'native.npy')[indices(rows,'val')])
    meta['baseline_sha256']=digest(args.baseline)
    for part in ('train','val'):
        t=targets[indices(rows,part)]
        print(part,dict(zip(READERS,np.isfinite(t[:,:,0]).any(2).sum(0).tolist())),flush=True)
    (args.out/'index.json').write_text(json.dumps(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=Path('models/interfaces.pt'))
    p.add_argument('--out',type=Path,required=True)
    build(p.parse_args())
