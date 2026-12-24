"""Compare released CUBS contours directly, without fitting a model."""
import argparse
import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

METHODS = ('CNR_IT', 'INESCTEC_PT', 'POLITO_IT', 'TUM_DE', 'UCY_CY')
FIELDS = ('li_mae_mm', 'ma_mae_mm', 'thickness_bias_mm', 'mean_thickness_abs_error_mm',
          'local_thickness_mae_mm', 'first_mm', 'middle_mm', 'last_mm', 'span_mm')


def read_trace(data):
    if not data.strip():
        raise ValueError('empty trace')
    xy = np.loadtxt(io.BytesIO(data), ndmin=2)
    if xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError('invalid points')
    if xy[0, 0] > xy[-1, 0]:
        xy = xy[::-1]
    if (np.diff(xy[:, 0]) <= 0).any():
        raise ValueError('nonmonotonic x')
    return xy


def compare(traces, scale):
    """Evaluate vertical differences in the shared horizontal domain."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid calibration')
    start = max(t[0, 0] for t in traces)
    stop = min(t[-1, 0] for t in traces)
    cols = np.arange(np.ceil(start), np.floor(stop)+1)
    if len(cols) < 3:
        raise ValueError('insufficient overlap')
    knots = np.unique(np.concatenate([t[:,0] for t in traces]))
    knots = knots[(knots >= start) & (knots <= stop)]
    for li, ma in (traces[:2], traces[2:]):
        if (np.interp(knots,*ma.T) <= np.interp(knots,*li.T)).any():
            raise ValueError('crossed or touching boundaries')
    li, ma, auto_li, auto_ma = [np.interp(cols,*t.T) * scale for t in traces]
    error = (auto_ma - auto_li) - (ma - li)
    thirds = [np.abs(chunk).mean() for chunk in np.array_split(error, 3)]
    return dict(li_mae_mm=np.abs(auto_li-li).mean(), ma_mae_mm=np.abs(auto_ma-ma).mean(),
                thickness_bias_mm=error.mean(), mean_thickness_abs_error_mm=abs(error.mean()),
                local_thickness_mae_mm=np.abs(error).mean(), first_mm=thirds[0],
                middle_mm=thirds[1], last_mm=thirds[2], span_mm=(cols[-1]-cols[0])*scale)


def write(path, rows):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(archive, out):
    out.mkdir(parents=True, exist_ok=False)
    records, exclusions, summary = [], [], []
    with archive.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    with ZipFile(archive) as z:
        root, = [s[:-len('readme-CUBS.txt')] for s in z.namelist() if s.endswith('readme-CUBS.txt')]
        scans = sorted(Path(s).stem for s in z.namelist() if s.startswith(root+'IMAGES/') and s.endswith('.tiff'))
        if len(set(scans)) != 2176 or len(scans) != 2176:
            raise ValueError('Expected CUBS version 1')
        for method in METHODS:
            subjects = defaultdict(list)
            failures = Counter()
            for case in scans:
                try:
                    scale = float(z.read(f'{root}CF/{case}_CF.txt'))
                    traces = [read_trace(z.read(f'{root}SEGMENTATIONS/{folder}/{case}-{key}.txt'))
                              for folder in ('Manual-A1', 'Computerized-'+method) for key in ('LI','MA')]
                    values = compare(traces, scale)
                except (KeyError, ValueError) as exc:
                    reason = 'missing file' if isinstance(exc, KeyError) else str(exc)
                    failures[reason] += 1
                    continue
                subject = case.rsplit('_', 1)[0]
                subjects[subject].append([values[k] for k in FIELDS])
                records.append(dict(method=method, case_id=case, subject_id=subject, **values))
            for reason, count in failures.items():
                exclusions.append(dict(method=method, reason=reason, scans=count))
            means = np.array([np.mean(rows, axis=0) for rows in subjects.values()])
            if len(means) < 2:
                raise ValueError('Insufficient subjects for '+method)
            rng = np.random.default_rng(42)
            errors = means[:, FIELDS.index('mean_thickness_abs_error_mm')]
            boot = rng.choice(errors, (2000,len(errors))).mean(axis=1)
            low, high = np.percentile(boot, [2.5,97.5])
            summary.append(dict(method=method, scans=len(scans)-sum(failures.values()),
                                excluded=sum(failures.values()), subjects=len(means),
                                **dict(zip(FIELDS, means.mean(axis=0))),
                                mean_thickness_mae_low95=low, mean_thickness_mae_high95=high))
    write(out/'per_scan.csv', records)
    write(out/'summary.csv', summary)
    if exclusions:
        write(out/'exclusions.csv', exclusions)
    (out/'archive.sha256').write_text(digest+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)
