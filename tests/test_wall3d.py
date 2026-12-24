import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

from src import engine
from src.cain import classes
from src.wall3d import load_pair, measure, nested_loss
from test_project import cli


def save(path, data, dx=.25):
    obj = nib.Nifti1Image(data, np.diag([dx, .25, .5, 1]))
    obj.header.set_xyzt_units('mm')
    nib.save(obj, path)


def fixture(root):
    i, j, z = np.indices((24, 24, 16))
    r2 = (i - 12)**2 + (j - 12)**2
    rows = []
    for k, split in enumerate(('train', 'train', 'val', 'test', 'test')):
        row = dict(case_id=f'case{k}', subject_id=f's{k}', split=split,
                   expert='simulated', annotation='manual', release='simulation', modality='US',
                   split_index=8, cca_side='low')
        x = np.random.default_rng(k).normal(size=z.shape).astype('f')
        for key, data in [('image', x), ('lib', (r2 <= 16).astype('u1')),
                          ('mab', (r2 <= 36).astype('u1'))]:
            row[key] = str(root / f'{key}{k}.nii.gz')
            save(row[key], data)
        rows.append(row)
    engine.write_csv(root/'data.csv', rows)
    return rows


class WallTests(unittest.TestCase):
    def test_external_predictions(self):
        from scripts.compare_volumes import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)[-2:]
            for r in rows:
                for key in ('lib', 'mab'):
                    name = 'auto_'+Path(r[key]).name
                    shutil.copyfile(r[key], root/name)
                    r['pred_'+key] = name
            path = root/'external.csv'
            engine.write_csv(path, rows)
            evaluate(path, root/'first')
            with (root/'first'/'summary.csv').open() as f:
                errors = [r for r in csv.DictReader(f) if r['metric']=='vwv_error_mm3']
            self.assertEqual(len(errors), 3)
            self.assertTrue(all(float(r['mean'])==0 and r['n_total']=='2' for r in errors))
            save(root/rows[0]['pred_lib'], np.zeros((24,24,16),dtype='u1'), .4)
            with self.assertRaisesRegex(ValueError, 'grid mismatch'):
                evaluate(path, root/'second')
            rows[0]['pred_lib'] = rows[0]['lib']
            engine.write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, 'reference mask'):
                evaluate(path, root/'third')

    def test_error_attribution(self):
        i, j, z = np.indices((32, 32, 10))
        r = (i-16)**2 + (j-16)**2
        ref = classes(r <= 9, r <= 36)
        pred = classes(r <= 9 + 7*(z >= 5), r <= 36 + 13*(z < 5))
        row = dict(case_id='x', subject_id='s', expert='sim', split_index='5', cca_side='high')
        rows, slices = measure(row, pred, ref, (.25,.25,.5), 'A')
        whole, cca, bif = rows
        self.assertLess(cca['vwv_error_mm3'], 0)
        self.assertGreater(bif['vwv_error_mm3'], 0)
        self.assertEqual(whole['vwv_error_mm3'], sum(s['vwv_error_mm3'] for s in slices))
        for item in rows:
            self.assertEqual(item['vwv_error_mm3'], item['mab_error_mm3']-item['lib_error_mm3'])
        self.assertEqual(slices[0]['region'], 'bifurcation')
        perfect, _ = measure(row, ref, ref, (.25,.25,.5), 'A')
        self.assertTrue(all(r['wall_dice']==1 and r['disagreement_mm3']==0 for r in perfect))
        with self.assertRaises(ValueError):
            measure(dict(row, split_index=0), pred, ref, (1,1,1), 'A')

    def test_geometry_and_nesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = fixture(Path(tmp))[0]
            x, y, sp = load_pair(row)
            self.assertEqual(sp, (.25,.25,.5))
            with self.assertRaisesRegex(ValueError, 'outside'):
                load_pair(dict(row, lib=row['mab'], mab=row['lib']))
            save(row['lib'], (y==2).astype('u1'), .5)
            with self.assertRaisesRegex(ValueError, 'grid'):
                load_pair(row)

    def test_padding(self):
        x = torch.randn(1,3,4,4,4,requires_grad=True)
        y = torch.zeros((1,4,4,4),dtype=torch.long)
        y[:, 0] = -100
        nested_loss(x,y).backward()
        self.assertEqual(x.grad[:,:,0].abs().sum().item(),0)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = fixture(d)
            common = ['--task','wall3d','--manifest',d/'data.csv']
            cli('scripts/inspect_dataset.py',*common,'--out',d/'check')
            config = yaml.safe_load(Path('configs/experiment.yaml').read_text())
            config['wall3d'].update(base=1,patch=[24,24,16])
            (d/'config.yaml').write_text(yaml.safe_dump(config))
            cli('train.py',*common,'--out',d/'model','--config',d/'config.yaml',
                '--device','cpu','--epochs',1)
            args = ['compare.py',*common,'--checkpoint',d/'model/best.pt','--device','cpu']
            cli(*args,'--out',d/'eval')
            for name, count in [('per_case_metrics',24),('per_slice',128)]:
                with (d/'eval'/f'{name}.csv').open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),count)
            for name in ('cca','bifurcation','whole'):
                with (d/'eval'/name/'summary.csv').open() as f:
                    self.assertTrue(any(r['metric']=='absolute_error_mm3' and r['n_paired']=='2'
                                        for r in csv.DictReader(f)))
            save(rows[-1]['lib'],np.zeros((24,24,16),dtype='u1'))
            with self.assertRaisesRegex(ValueError,'changed split'):
                cli(*args,'--out',d/'changed')
