"""Predict a far-wall strip using the scan and its pixel calibration only."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.prepare_full import resize
from scripts.select_interfaces import combine
from src.interfaces import locator, locate, profiles, boundaries, rasterize
from src.io import read_array
from src.preprocess import normalize_image


def locate_edges(image,spacing,base,bundle):
    if image.ndim==3 and image.shape[-1]==3:
        image=image @ [.299,.587,.114]
    if image.ndim!=2:
        raise ValueError('Expected grayscale or RGB scan')
    image=normalize_image(image)
    x=np.rint(255*resize(image)).clip(0,255).astype('uint8')
    prob=locate(base,x[None])[0]
    features,anchor=profiles(image,prob,spacing)
    offsets=combine(bundle,torch.from_numpy(features[None]))[0]
    edges=boundaries(offsets,anchor,spacing,image.shape[1])
    return image,edges


def predict(image,spacing,base,bundle):
    image,edges=locate_edges(image,spacing,base,bundle)
    return rasterize(edges,image.shape[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--spacing',required=True,type=float,help='Verified isotropic mm per pixel')
    p.add_argument('--locator',type=Path,default=Path('models/farwall.pt'))
    p.add_argument('--checkpoint',type=Path,default=Path('models/interfaces.pt'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if digest(args.locator)!=ck['locator']:
        raise ValueError('Locator does not match the trained reader')
    mask=predict(read_array(args.image),args.spacing,locator(args.locator),ck)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('xb') as f:
        Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
