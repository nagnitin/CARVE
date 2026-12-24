"""Exploratory CPU pilot on left-side CUBS images from the public v1 ZIP."""
import argparse
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine import compare, train, write_csv
from src.datasets import load
from cubs_reference import read_trace
import numpy as np


def prepare(archive, root, origin):
    data = root/'inputs'
    data.mkdir(parents=True)
    rows, exclusions = [], []
    with ZipFile(archive) as z:
        prefix, = [x[:-len('readme-CUBS.txt')] for x in z.namelist() if x.endswith('readme-CUBS.txt')]
        ids = sorted(Path(s).stem[:-2] for s in z.namelist()
                     if s.startswith(prefix+'IMAGES/') and s.endswith('_L.tiff'))
        if len(set(ids)) != 1088 or len(ids) != 1088:
            raise ValueError('Expected 1088 distinct subjects')
        random.Random(42).shuffle(ids)
        # Match make_splits.py on the complete cohort before selecting a subset.
        test = round(.2*len(ids))
        val = round(.15*len(ids))
        for split, pool, count in [('train', ids[test+val:], 64),
                                   ('val', ids[test:test+val], 12), ('test', ids[:test], 24)]:
            accepted = 0
            for subject in pool:
                if accepted == count:
                    break
                case = subject+'_L'
                image = data/f'{case}.tiff'
                image.write_bytes(z.read(f'{prefix}IMAGES/{case}.tiff'))
                row = dict(case_id=case, subject_id=subject, image=str(image), split=split,
                           annotation='manual', expert='Manual-A1', release='CUBS-v1', modality='US',
                           coordinates='xy0_far', pixel_spacing_mm=z.read(f'{prefix}CF/{case}_CF.txt').decode().strip())
                try:
                    for key in ('LI','MA'):
                        xy = read_trace(z.read(f'{prefix}SEGMENTATIONS/Manual-A1/{case}-{key}.txt'))
                        path = data/f'{case}-{key}.txt'
                        np.savetxt(path, xy-origin, fmt='%.8f')
                        row[key.lower()+'_contour'] = str(path)
                    load(row, 'cubs')
                except ValueError as exc:
                    exclusions.append(dict(case_id=case, reason=str(exc)))
                    continue
                accepted += 1
                rows.append(row)
            if accepted != count:
                raise ValueError('Too few eligible scans')
    if exclusions:
        write_csv(root/'exclusions.csv', exclusions)
    write_csv(root/'split.csv', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--origin', type=int, required=True, choices=[0,1],
                   help='Exploratory coordinate assumption, subtracted from both x and y')
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    prepare(args.archive, root, args.origin)
    config = dict(cubs=dict(base=4, patch=[192,256]), seed=42, epochs=8, patience=8,
                  batch_size=4, lr=.001, tolerance=1., assumed_origin=args.origin)
    (root/'pilot.yaml').write_text(yaml.safe_dump(config))
    common = dict(task='cubs', manifest=root/'split.csv', device='cpu')
    train(argparse.Namespace(**common, config=root/'pilot.yaml', out=root/'model', resume=False))
    compare(argparse.Namespace(**common, checkpoint=root/'model/best.pt', out=root/'evaluation'))


if __name__ == '__main__':
    main()
