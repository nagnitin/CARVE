import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.predict_recovery import predict
from src.pyramid import Pyramid
from src.recovery import constrained_map, global_path, recover


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_full_frame_gradients(self):
        net = Pyramid()
        x = torch.rand(2, 1, 256, 320, requires_grad=True)
        out = net(x)
        self.assertEqual(out.shape, (2, 256, 320))
        out.square().mean().backward()
        self.assertGreater(float(x.grad[:, :, :64].abs().sum()), 0)
        for conv in net.lateral:
            self.assertGreater(float(conv.weight.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            net(x[:, :, :192])

    def test_path_bridges_false_peak(self):
        a = np.zeros((96, 100), dtype="f")
        a[59:62] = 0.85
        a[59:62, 35:60] = 0
        a[8:12, 35:60] = 1
        band, path, support = constrained_map(a, a)
        self.assertTrue(np.all(path == 60))
        self.assertEqual(band[10, 50], 0)
        self.assertGreater(band[60, 50], 0)
        self.assertGreater(support[10], support[50])

    def test_sloped_wall(self):
        y = np.arange(100) // 4 + 10
        p = np.zeros((60, 100))
        p[y, np.arange(100)] = 1
        track = global_path(p)
        self.assertLessEqual(np.abs(np.diff(track)).max(), 1)
        self.assertLess(np.abs(track - y).mean(), 1)
        with self.assertRaises(ValueError):
            global_path(p * np.nan)

    def test_recovery_and_abstention(self):
        good = np.tile([[98.0], [102.0]], (1, 160))
        bad = good.copy()
        bad[:, 50:110] -= 30
        path = np.full(80, 100)
        for confidence in (0.0, 1.0):
            out, trigger = recover(bad, good, path, np.full(80, confidence), 256, 8, 0.0)
            self.assertEqual(trigger.sum(), 60 if confidence else 0)
            np.testing.assert_allclose(out[:, 80], (good if confidence else bad)[:, 80])
            self.assertTrue((out[1] > out[0]).all())
        out, _ = recover(good, bad, path, np.ones(80), 256, 8, 0.25)
        np.testing.assert_allclose(out, 0.75 * good + 0.25 * bad)

    def test_release(self):
        models = Path(__file__).resolve().parents[1] / "models"
        image = np.random.default_rng(42).normal(size=(464, 618)).astype("f")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "case"
            predict(image, 0.08, models, out)
            with Image.open(out / "mask.png") as mask:
                self.assertEqual(mask.size, (618, 464))
            table = np.loadtxt(out / "interfaces.csv", delimiter=",", skiprows=1)
            self.assertEqual(table.shape, (618, 5))
            self.assertTrue((table[:, 2] > table[:, 1]).all())
            self.assertTrue(np.isin(table[:, 4], [0, 1]).all())
            np.testing.assert_allclose(table[:, 3], (table[:, 2] - table[:, 1]) * 0.08, atol=1e-6)
