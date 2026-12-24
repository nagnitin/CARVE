from io import BytesIO
import unittest
from zipfile import ZipFile
import numpy as np
import torch

from src.observers import (annotations, highres, spread, refine, ObserverNet, observer_loss,
                           predict_offsets, SAMPLES)
from scripts.train_observers import jitter_profiles
from scripts.select_observers import uncertainty_report


class ObserverTests(unittest.TestCase):
    def test_reader_span_and_missing(self):
        with ZipFile(BytesIO(),'w') as z:
            for key in ('Manual-A1','Manual-A2'):
                prefix='SEGMENTATIONS/'+key+'/x-'
                z.writestr(prefix+'LI.txt','1 3\n9 3')
                z.writestr(prefix+'MA.txt','3 5\n9 5' if key=='Manual-A1' else '2 1\n8 1')
            edges=annotations(z,'',dict(case='x',shape=(12,12)),0)
            self.assertTrue(np.isnan(edges[1:]).all())
            self.assertTrue(np.isnan(edges[0,:,:3]).all())
            np.testing.assert_allclose(edges[0,:,5],[3,5])

    def test_repeat_is_one_reader(self):
        edges=torch.tensor([0.,2.,4.,7.]).view(1,4,1,1)
        self.assertEqual(float(spread(edges)),4.)
        edges[:,3]=float('nan')
        self.assertEqual(float(spread(edges)),3.)
        edges[:,2]=float('nan')
        self.assertTrue(torch.isnan(spread(edges)).all())

    def test_sampling_and_order(self):
        image=np.tile(np.arange(64,dtype='f')[:,None],(1,71))
        bounds=np.tile([[20.],[29.]],(1,71))
        x=highres(image,bounds,.075)
        self.assertEqual(x.shape,(102,71))
        self.assertAlmostEqual(float(x[25,17]),20.5)
        self.assertAlmostEqual(float(x[SAMPLES+24,17]),29.)
        with self.assertRaises(ValueError):
            highres(image,bounds,0)
        out=predict_offsets(ObserverNet(),torch.from_numpy(x[None]))[0]
        self.assertTrue((out[2:]>0).all())
        actual=refine(bounds,out,.075,.75,3,1.)
        self.assertTrue((actual[0]<actual[1]).all())

    def test_masked_multi_loss(self):
        target=torch.full((2,4,2,8),float('nan'))
        target[:,:3,:,:4]=.2
        pred=torch.zeros_like(target,requires_grad=True)
        estimate=torch.ones((2,2,8),requires_grad=True)
        loss=observer_loss(pred,estimate,target,spread(target))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(pred.grad[:,:3,:,:4].abs().min()>0)
        self.assertFalse(pred.grad[:,3].any())
        self.assertFalse(pred.grad[:,:,:,4:].any())
        self.assertFalse(estimate.grad[:,:,4:].any())
        self.assertTrue(estimate.grad[:,:,:4].abs().min()>0)

    def test_jitter_keeps_reader_distances(self):
        x=torch.rand(8,102,39)
        x[:,98]=.9
        labels=torch.rand(8,4,2,39)
        _,moved=jitter_profiles(x,labels)
        torch.testing.assert_close(spread(labels),spread(moved))

    def test_quartiles(self):
        target=np.zeros((1,4,2,12),dtype='f')
        target[:,2]=np.arange(12)
        target[:,3]=np.nan
        output=np.tile(np.arange(12),(1,4,1))
        rows=uncertainty_report(output,target)
        self.assertEqual(len(rows),8)
        self.assertTrue(all(r['mae_mm']==0 for r in rows))
        self.assertEqual(sum(r['columns'] for r in rows),24)
