"""Context for validation scores. Compare manual traces on their common span."""
import argparse
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from src.preprocess import wall


def agreement(archive,cache):
    meta=json.loads((cache/'index.json').read_text())
    if digest(archive)!=meta['archive']:
        raise ValueError('Archive mismatch')
    with ZipFile(archive) as z:
        for observer in ("Manual-A1'",'Manual-A2'):
            scores={}
            for row in meta['rows']:
                if row['split']!='val':
                    continue
                def mask(key):
                    prefix=meta['root']+'SEGMENTATIONS/'+key+'/'+row['case']
                    xy=[np.loadtxt(io.BytesIO(z.read(prefix+'-'+s+'.txt')))-meta['origin']
                        for s in ('LI','MA')]
                    return wall(*xy,row['shape'])
                a=mask('Manual-A1')
                try:
                    b=mask(observer)
                except (ValueError,KeyError):
                    continue
                valid=(a>=0)&(b>=0)
                x,y=a[valid],b[valid]
                if x.sum()+y.sum()>0:
                    scores.setdefault(row['subject'],[]).append(2*(x&y).sum()/(x.sum()+y.sum()))
            print(observer,len(scores),'subjects',sum(map(len,scores.values())),'scans',
                  np.mean([np.mean(v) for v in scores.values()]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    args=p.parse_args()
    agreement(args.archive,args.cache)
