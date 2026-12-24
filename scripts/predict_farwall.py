"""Predict a native-resolution 2D far-wall strip from one image without annotations."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_full import resize
from src.farwall import FarWall, decode
from src.io import read_array
from src.preprocess import normalize_image


@torch.inference_mode()
def predict_image(image, checkpoint):
    if image.ndim==3 and image.shape[-1]==3:
        image=image @ [.299,.587,.114]
    if image.ndim!=2:
        raise ValueError('Expected grayscale or RGB scan')
    prepared=np.rint(255*resize(normalize_image(image))).clip(0,255)
    model=FarWall()
    model.load_state_dict(checkpoint['model'])
    model.eval()
    scores=model(torch.tensor(prepared)[None,None]/255.)
    p=decode(scores,checkpoint['mode'])
    native=F.interpolate(p[:,None],size=image.shape,mode='bilinear',align_corners=False)
    return native[0,0].numpy()>=checkpoint['cut']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    mask=predict_image(read_array(args.image),ck)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('xb') as f:
        Image.fromarray(mask.astype('uint8')*255).save(f,format='PNG')
