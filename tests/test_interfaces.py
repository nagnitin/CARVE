import unittest

import numpy as np
import torch

from scripts.compare_interfaces import aggregate
from scripts.train_interfaces import counts, indices
from scripts.select_interfaces import adjust, combine
from src.interfaces import (Interfaces, EdgeReader, boundaries, boundary_loss, profiles,
                            rasterize, shift_profiles)


class InterfaceTests(unittest.TestCase):
    def test_calibration_and_grid(self):
        p=np.zeros((256,320),dtype='f')
        p[150:155]=1
        image=np.zeros((464,618),dtype='f')
        x,anchor=profiles(image,p,.075)
        self.assertEqual(x.shape,(102,320))
        bounds=boundaries(np.array([np.full(320,-4.),np.full(320,4.)]),anchor,.075,618)
        self.assertEqual(bounds.shape,(2,618))
        np.testing.assert_allclose(bounds[1]-bounds[0],8,atol=.0001)
        for bad in [0,-1,np.nan]:
            with self.assertRaises(ValueError):
                profiles(image,p,bad)

    def test_native_counts_match_raster(self):
        rng=np.random.default_rng(1)
        for width in [618,800]:
            ref=np.stack([rng.integers(100,150,width),rng.integers(151,160,width)]).astype(float)
            ref[:,:40]=np.nan
            pred=ref.copy()
            pred[:,:40]=np.array([[10],[40]])
            pred+=rng.normal(0,2,pred.shape)
            pred.sort(axis=0)
            a,b=rasterize(pred,300),rasterize(ref,300)
            a[:,:40]=False
            np.testing.assert_equal(counts(pred,ref),[(a&b).sum(),a.sum(),b.sum()])

    def test_ordering_and_masked_loss(self):
        for cls in (Interfaces,EdgeReader):
            model=cls()
            x=torch.randn(2,102,320)
            pred=model(x)
            self.assertTrue((pred[:,0]<pred[:,1]).all())
            pred.retain_grad()
            target=torch.zeros_like(pred)
            target[:,1]=6
            target[:,:,:60]=float('nan')
            boundary_loss(pred,target).backward()
            self.assertTrue(torch.isfinite(pred.grad).all())
            self.assertFalse(pred.grad[:,:,:60].any())

    def test_shifts_and_blending(self):
        x=torch.randn(2,102,320)
        shifted=shift_profiles(x,torch.tensor([1,-1]))
        self.assertTrue(torch.equal(shifted[0,0],x[0,1]))
        self.assertTrue(torch.equal(shifted[1,0],x[1,0]))
        components=[dict(model=c().state_dict(),reader=key,jitter=j,weight=.5)
                    for c,key,j in [(Interfaces,'profile',0),(EdgeReader,'edge',2)]]
        pred=combine(dict(components=components,scale=1.),x)
        self.assertTrue((pred[:,0]<pred[:,1]).all())
        np.testing.assert_allclose(adjust(pred,1.04).mean(1),pred.mean(1),atol=1e-5)

    def test_pairing(self):
        with self.assertRaises(ValueError):
            indices([dict(subject='a',split='train'),dict(subject='a',split='test')],'train')
        pairs=[]
        for subject,dice in [('a',.2),('a',.6),('b',.8)]:
            row=dict(subject=subject)
            for metric in ('dice','iou','precision','recall','area_ratio'):
                row['previous_'+metric]=dice
                row['refined_'+metric]=dice+.1
            pairs.append(row)
        result=aggregate(pairs)[0]
        self.assertAlmostEqual(result['previous'],.6)
        self.assertAlmostEqual(result['low95'],.1)
        self.assertEqual(result['higher'],2)
