import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.compare_full import evaluate
from scripts.prepare_full import partition
from scripts.predict_farwall import predict_image
from scripts.score_full import overlap
from scripts.train_full import pilot_cases
from src.engine import write_csv
from src.farwall import FarWall, decode, objective


class FarWallTests(unittest.TestCase):
    def test_split_by_participant(self):
        ids=[f'clin_{i:04d}' for i in range(1088)]
        a=partition(ids)
        self.assertEqual(a,partition(ids[::-1]+ids))
        self.assertEqual([list(a.values()).count(k) for k in ('train','val','test')],[707,163,218])

    def test_partition_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pilot.csv'
            write_csv(path,[dict(case_id='s_L',subject_id='s',split='train')])
            with self.assertRaises(ValueError):
                pilot_cases(path,[dict(case='s_L',subject='s',split='test')])

    def test_unknown_columns(self):
        scores=torch.zeros(1,256,320,requires_grad=True)
        y=torch.zeros_like(scores,dtype=torch.uint8)
        y[:,142:147]=254
        y[:,:,:10]=255
        objective(scores,y).backward()
        self.assertEqual(float(scores.grad[:,:,:10].abs().sum()),0)
        self.assertLess(float(scores.grad[0,144,11]),0)
        self.assertGreater(float(scores.grad[0,83,11]),0)

    def test_band_suppresses_distant_peak(self):
        logits=torch.full((1,256,320),-10.)
        logits[:,150:155]=8
        logits[:,85,15]=7
        self.assertGreater(float(decode(logits,'raw')[0,85,15]),.9)
        band=decode(logits,'band')
        self.assertEqual(float(band[0,85,15]),0)
        self.assertGreater(float(band[0,152,15]),.9)

    def test_native_size_and_overlap(self):
        image=np.random.default_rng(3).integers(256,size=(77,95,3),dtype=np.uint8)
        ck=dict(model=FarWall().state_dict(),mode='raw',cut=.5)
        self.assertEqual(predict_image(image,ck).shape,(77,95))
        mask=np.array([[-100,0,1],[-100,1,0]])
        pred=np.array([[True,False,True],[True,True,False]])
        self.assertEqual(overlap(pred,mask)['dice'],1)
        self.assertEqual(overlap(pred&False,mask)['dice'],0)

    def test_subject_averaging(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            cases=['a_L','a_R','b_L','c_L','d_L']
            write_csv(d/'pilot.csv',[dict(case_id=k,subject_id=k[0],split='test') for k in ('a_L','b_L')])
            for name,methods in [('a',['pilot']),('b',['raw','selected'])]:
                (d/name).mkdir()
                (d/name/'run.json').write_text(json.dumps(dict(archive='same',origin=0,split='test')))
                rows=[dict(case=k,subject=k[0],method=m,dice=int(k[0]=='a'),iou=1,
                           precision=1,recall=1,area_ratio=1) for k in cases for m in methods]
                write_csv(d/name/'scans.csv',rows)
            evaluate(d/'a',d/'b',d/'pilot.csv',d/'summary.csv')
            with (d/'summary.csv').open() as f:
                first=next(csv.DictReader(f))
            self.assertEqual(float(first['dice']),.25)
            self.assertEqual(float(first['dice_change']),0.)
            write_csv(d/'b'/'scans.csv',rows[:-1])
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                evaluate(d/'a',d/'b',d/'pilot.csv',d/'other.csv')
