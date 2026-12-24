"""Build a local CUBS v1 cache. Images and labels use separate arrays."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import wall, normalize_image

SIZE = (256, 320)


def partition(ids):
    subjects = sorted(set(ids))
    random.Random(42).shuffle(subjects)
    t, v = round(.2*len(subjects)), round(.15*len(subjects))
    return {s: 'test' if i<t else 'val' if i<t+v else 'train'
            for i,s in enumerate(subjects)}


def read(z, root, case, origin):
    with Image.open(io.BytesIO(z.read(root+'IMAGES/'+case+'.tiff'))) as im:
        image = np.asarray(im)
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image @ [.299,.587,.114]
    if image.ndim != 2:
        raise ValueError('Invalid raster')
    spacing = float(z.read(root+'CF/'+case+'_CF.txt'))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Invalid calibration')
    curves = [np.loadtxt(io.BytesIO(z.read(root+'SEGMENTATIONS/Manual-A1/'+case+'-'+k+'.txt')))-origin
              for k in ('LI','MA')]
    mask = wall(*curves, image.shape)
    if not (mask==1).any():
        raise ValueError('Empty wall')
    return normalize_image(image), mask, spacing


def resize(array):
    return np.asarray(Image.fromarray(array.astype('f')).resize(SIZE[::-1],Image.Resampling.BILINEAR))


def prepare(archive, out, origin):
    out.mkdir(parents=True,exist_ok=False)
    rows, excluded, seen = [], [], {}
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    with ZipFile(archive) as z:
        root, = [s[:-len('readme-CUBS.txt')] for s in z.namelist() if s.endswith('readme-CUBS.txt')]
        cases = sorted(Path(s).stem for s in z.namelist() if s.startswith(root+'IMAGES/') and s.endswith('.tiff'))
        split = partition(s[:-2] for s in cases)
        if len(split)!=1088 or cases != sorted(s+'_'+side for s in split for side in 'LR'):
            raise ValueError('Expected CUBS v1 left and right scans')
        arrays = [np.lib.format.open_memmap(out/(key+'.npy'), mode='w+', dtype='uint8',
                                           shape=(len(cases),*SIZE)) for key in ('image','mask')]
        for case in cases:
            try:
                image, mask, spacing = read(z,root,case,origin)
            except (KeyError, ValueError) as exc:
                excluded.append(dict(case=case,reason=str(exc)))
                continue
            h = hashlib.sha256(image.tobytes()).hexdigest()
            if h in seen:
                raise ValueError(f'Duplicate images {case} and {seen[h]}')
            seen[h] = case
            i = len(rows)
            arrays[0][i] = np.rint(255*resize(image)).clip(0,255)
            valid = resize(mask>=0) > .999
            target = np.rint(254*resize(mask==1)).clip(0,254)
            arrays[1][i] = np.where(valid,target,255)
            rows.append(dict(case=case, subject=case[:-2], split=split[case[:-2]],
                             shape=list(image.shape), spacing=spacing))
        for a in arrays:
            a.flush()
    meta = dict(archive=digest, origin=origin, root=root, rows=rows, excluded=excluded)
    (out/'index.json').write_text(json.dumps(meta))
    print('Excluded', len(excluded))
    for part in ('train','val','test'):
        subset = [r for r in rows if r['split']==part]
        print(part,len(subset),len(set(r['subject'] for r in subset)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--origin',type=int,required=True,choices=[0,1])
    args = p.parse_args()
    prepare(args.archive,args.out,args.origin)
