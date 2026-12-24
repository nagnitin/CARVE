"""Evaluate externally generated nested masks on the same grid as the expert."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cain import classes
from src.datasets import manifest
from src.engine import write_csv
from src.io import volume
from src.wall3d import load_pair, measure, MEASURES


def evaluate(path, out):
    rows = manifest(path, split=False)
    if any(row.get('split') not in ('', 'test') for row in rows):
        raise ValueError('Supply only held-out scans for external evaluation')
    results, profiles = [], []
    signature = hashlib.sha256(path.read_bytes())
    for row in rows:
        _, truth, spacing = load_pair(row)
        _, affine, _ = volume(row['image'])
        predicted = []
        for key in ('image','lib','mab','pred_lib','pred_mab'):
            if not row.get(key):
                raise ValueError('Missing '+key)
            source = (path.parent / row[key]).resolve(strict=True)
            with source.open('rb') as f:
                signature.update(hashlib.file_digest(f,'sha256').digest())
            if key.startswith('pred_'):
                if source in (Path(row['lib']), Path(row['mab'])):
                    raise ValueError('Prediction points to a reference mask')
                data, transform, _ = volume(source)
                if data.shape != truth.shape or not np.allclose(affine,transform,rtol=0,atol=1e-4):
                    raise ValueError('Prediction grid mismatch')
                predicted.append(data)
        cases, slices = measure(row, classes(*predicted), truth, spacing, 'external')
        results.extend(cases)
        profiles.extend(slices)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'per_case_metrics.csv', results)
    write_csv(out/'per_slice.csv', profiles)
    subject_rows, summary = [], []
    rng = np.random.default_rng(42)
    for region in ('whole','cca','bifurcation'):
        groups = {}
        for item in results:
            if item['region'] == region:
                groups.setdefault(item['subject_id'], []).append(item)
        subjects = []
        for key, scans in groups.items():
            means = {m: np.mean([s[m] for s in scans]) for m in MEASURES}
            subjects.append(dict(subject_id=key, region=region, scans=len(scans), **means))
        subject_rows.extend(subjects)
        for metric in MEASURES:
            values = np.array([s[metric] for s in subjects])
            values = values[np.isfinite(values)]
            lo = hi = sd = np.nan
            if len(values) > 1:
                sd = np.std(values, ddof=1)
                boot = [rng.choice(values, (100,len(values))).mean(1) for _ in range(20)]
                lo, hi = np.percentile(np.concatenate(boot), (2.5,97.5))
            summary.append(dict(region=region, metric=metric, n_total=len(subjects),
                                n_defined=len(values), mean=values.mean() if len(values) else np.nan,
                                sd=sd, low95=lo, high95=hi))
    write_csv(out/'subjects.csv', subject_rows)
    write_csv(out/'summary.csv', summary)
    (out/'run.json').write_text(json.dumps(dict(input_digest=signature.hexdigest(), seed=42,
                                                release=rows[0]['release']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.manifest, args.out)
