"""Compare the second pass with its matching first pass at subject level."""
import argparse
import csv
from pathlib import Path
import numpy as np


def effects(path, metrics):
    with path.open(encoding='utf-8-sig') as f:
        subjects = {}
        for row in csv.DictReader(f):
            key = (row['unit'], row['subject_id'].casefold())
            group = subjects.setdefault(key, {})
            if row['method'] in group:
                raise ValueError('Repeated method for a subject')
            group[row['method']] = row
    if not subjects or any(set(group) != set('ABCD') for group in subjects.values()):
        raise ValueError('Require all four methods for each subject')
    for unit in sorted({key[0] for key in subjects}):
        groups = [r for key, r in sorted(subjects.items()) if key[0] == unit]
        for metric in metrics:
            for first, second in [('A','C'),('B','D')]:
                delta = np.array([float(g[second][metric])-float(g[first][metric]) for g in groups])
                delta = delta[np.isfinite(delta)]
                lo = hi = np.nan
                if len(delta)>1:
                    rng = np.random.default_rng(42)
                    boot = [rng.choice(delta,(100,len(delta))).mean(axis=1) for _ in range(20)]
                    lo,hi = np.percentile(np.concatenate(boot),[2.5,97.5])
                yield dict(unit=unit, metric=metric, contrast=second+'-'+first, total=len(groups),
                           paired=len(delta), delta=delta.mean() if len(delta) else np.nan,
                           low95=lo, high95=hi, positive=int((delta>0).sum()),
                           zero=int((delta==0).sum()), negative=int((delta<0).sum()))


def export(path, output, metrics):
    rows = list(effects(path,metrics))
    with output.open('x',newline='',encoding='utf8') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subjects',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--metrics',nargs='+',default=['dice','assd','hd95','surface_dice'])
    args = parser.parse_args()
    export(args.subjects,args.out,args.metrics)
