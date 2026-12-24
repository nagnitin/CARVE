"""Pair pilot and optimized outputs on the same scans. Export aggregates only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

MEASURES = ('dice','iou','precision','recall','area_ratio')


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def evaluate(baseline, optimized, pilot_split, out, control=None):
    paths=[baseline,optimized]+([control] if control else [])
    runs=[json.loads((p/'run.json').read_text()) for p in paths]
    if any(runs[0][k]!=run[k] for run in runs[1:] for k in ('archive','origin','split')):
        raise ValueError('Different release, coordinate convention or split')
    if runs[0]['split']!='test':
        raise ValueError('Require final test scores')
    test=[r for r in read_csv(pilot_split) if r['split']=='test']
    original={r['case_id'] for r in test}
    prior={r['subject_id'] for r in test}
    grouped=defaultdict(dict)
    scores=read_csv(baseline/'scans.csv')+read_csv(optimized/'scans.csv')
    if control:
        scores.extend(dict(r,method='control') for r in read_csv(control/'scans.csv') if r['method']=='selected')
    for row in scores:
        key=(row['subject'],row['case'])
        if row['method'] in grouped[key]:
            raise ValueError('Repeated score')
        grouped[key][row['method']]=[float(row[k]) for k in MEASURES]
    if not original.issubset({c for s,c in grouped}) or not original:
        raise ValueError('Missing original scans')
    methods=['pilot']+(['control'] if control else [])+['raw','selected']
    if any(set(g)!=set(methods) for g in grouped.values()):
        raise ValueError('Incomplete pairing')
    output=[]
    for name,keep in [('all',lambda s,c: True),('original_left',lambda s,c: c in original),
                      ('new_subjects',lambda s,c: s not in prior)]:
        per_subject=defaultdict(list)
        for (subject,case),values in sorted(grouped.items()):
            if keep(subject,case):
                per_subject[subject].append([values[m] for m in methods])
        data=np.array([np.mean(a,axis=0) for a in per_subject.values()])
        if len(data)<2 or not np.isfinite(data).all():
            raise ValueError('Insufficient or nonfinite results')
        sampled=np.random.default_rng(42).integers(len(data),size=(5000,len(data)))
        for i,method in enumerate(methods):
            diff=data[:,i,0]-data[:,0,0]
            lo,hi=np.percentile(diff[sampled].mean(axis=1),[2.5,97.5])
            output.append(dict(cohort=name,method=method,subjects=len(data),
                               scans=sum(map(len,per_subject.values())),
                               **dict(zip(MEASURES,data[:,i].mean(axis=0))),
                               dice_change=diff.mean(),low95=lo,high95=hi,
                               improved=int((diff>0).sum()),worse=int((diff<0).sum())))
    with out.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','optimized','pilot-split','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--control',type=Path)
    a=p.parse_args()
    evaluate(a.baseline,a.optimized,a.pilot_split,a.out,a.control)
