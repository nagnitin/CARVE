import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.compare_interfaces import aggregate
from scripts.compare_subpixel import distribution
from scripts.predict_subpixel import predict
from scripts.train_subpixel import augment
from src.subpixel import DEPTH, RADIUS, SubpixelNet, native_strip, objective, sample


class SubpixelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.image = np.arange(64, dtype="f")[:, None] + np.zeros((64, 47), dtype="f")
        self.edges = np.array([20.25, 29.75])[:, None] + np.zeros((2, 47))
        self.x = torch.from_numpy(native_strip(self.image, self.edges, 0.08)[None])

    def test_phase_and_gradient(self):
        pixels = self.x[:, :-4].reshape(1, 2, DEPTH, 47)
        phase = self.x[:, -4:-2].requires_grad_()
        zoom = sample(pixels, phase, torch.tensor([-0.5, 0.0, 0.5]))
        np.testing.assert_allclose(zoom[0, :, 1].detach(), self.edges)
        np.testing.assert_allclose(zoom[0, :, 0].detach(), self.edges - 0.5)
        zoom.sum().backward()
        torch.testing.assert_close(phase.grad, torch.full_like(phase, 3.0))

    def test_native_padding_and_input_checks(self):
        edge = self.edges.copy()
        edge[0] = 0.1
        strip = native_strip(self.image, edge, 0.062)
        self.assertTrue((strip[:RADIUS] == 0).all())
        for spacing in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                native_strip(self.image, edge, spacing)
        with self.assertRaises(ValueError):
            native_strip(self.image, edge[::-1], 0.062)

    def test_jitter_coordinates(self):
        x = self.x.repeat(16, 1, 1)
        y = torch.zeros(16, 2, 47)
        a, b = augment(x, y)
        torch.testing.assert_close(a[:, -2] + b[:, 1] - b[:, 0], self.x[:, -2].expand(16, -1))
        self.assertTrue((a[:, -2] > 0).all())

    def test_order_and_masked_loss(self):
        x = self.x.clone()
        x[:, :-4] /= 64
        model = SubpixelNet()
        outputs = model(x)
        for out in outputs:
            self.assertEqual(out.shape, (1, 2, 47))
            self.assertTrue((x[:, -2] + out[:, 1] - out[:, 0] > 0).all())
        truth = torch.full_like(outputs[0], torch.nan)
        self.assertEqual(objective(outputs, truth, x[:, -2]).item(), 0.0)
        truth[:, :, 5:20] = 0
        outputs[1].retain_grad()
        objective(outputs, truth, x[:, -2]).backward()
        self.assertEqual(outputs[1].grad[:, :, 20:].abs().sum().item(), 0.0)
        for stage in [model.coarse, model.refiner]:
            self.assertTrue(torch.isfinite(stage[0].weight.grad).all())

    def test_metric_averages_sides_before_subjects(self):
        pairs = [
            {"subject": s, "previous_err": 1.0, "refined_err": v}
            for s, v in [("a", 0), ("a", 2), ("b", 3)]
        ]
        result = aggregate(pairs, metrics=("err",))[0]
        self.assertAlmostEqual(result["difference"], 1.0)

    def test_threshold_after_pairing(self):
        rows = [
            {"subject": s, "previous_dice": 0.9, "refined_dice": v}
            for s, v in [("a", 0.99), ("a", 0.7), ("b", 0.93)]
        ]
        old, new = distribution(rows)
        self.assertEqual(old["above_90"], 0)
        self.assertEqual(new["above_90"], 1)
        self.assertEqual(new["subjects"], 2)

    def test_released_pipeline(self):
        models = Path(__file__).resolve().parents[1] / "models"
        scan = np.random.default_rng(5).random((464, 618), dtype=np.float32)
        mask, edges = predict(scan, 0.075, models)
        self.assertEqual(mask.shape, scan.shape)
        self.assertEqual(edges.shape, (2, 618))
        self.assertTrue((edges[1] > edges[0]).all())
