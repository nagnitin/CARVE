"""Predict two interfaces and expected reader disagreement without any annotations."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.predict_interfaces import locate_edges
from src.interfaces import locator, rasterize
from src.io import read_array
from src.observers import highres, load_reader, predict_offsets, refine


def predict(image,spacing,base,bundle,checkpoint):
    image,edges=locate_edges(image,spacing,base,bundle)
    x=highres(image,edges,spacing)
    width=image.shape[1]
    x=np.pad(x,((0,0),(0,max(0,800-width))),mode='edge')
    estimates=predict_offsets(load_reader(checkpoint),torch.from_numpy(x[None]))[0,:,:width]
    refined=refine(edges,estimates,spacing,**checkpoint['settings'])
    return rasterize(refined,len(image)),refined,estimates[2:]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--spacing',required=True,type=float,help='Verified isotropic mm per pixel')
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    base=args.models/'farwall.pt'
    middle=args.models/'interfaces.pt'
    bundle=torch.load(middle,weights_only=True,map_location='cpu')
    ck=torch.load(args.models/'observers.pt',weights_only=True,map_location='cpu')
    if not ck['multi'] or digest(base)!=bundle['locator'] or digest(middle)!=ck['baseline']:
        raise ValueError('Mismatched model files')
    mask,edges,spread=predict(read_array(args.image),args.spacing,locator(base),bundle,ck)
    args.out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(mask.astype('uint8')*255).save(args.out/'mask.png')
    with (args.out/'interfaces.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['x_px','li_y_px','ma_y_px','thickness_mm','li_disagreement_mm','ma_disagreement_mm'])
        for x,((li,ma),(u,v)) in enumerate(zip(edges.T,spread.T,strict=True)):
            writer.writerow([x,li,ma,(ma-li)*args.spacing,u,v])
