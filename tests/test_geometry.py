import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.audit_boundaries import agreement, measure
from src.observers import refine
from src.subpixel import geometry_loss, load_model, native_strip, offsets


class GeometryTests(unittest.TestCase):
    def test_common_domain(self):
        a = np.array([[0, 2, 4, np.nan], [1, 5, 7, np.nan]])
        b = np.array([[np.nan, 3, 5, 2], [np.nan, 6, 8, 3]])
        result = measure(a, b, 0.1)
        self.assertEqual(result["columns"], 2)
        self.assertAlmostEqual(result["dice"], 0.75)
        self.assertAlmostEqual(result["center_px"], 1)
        self.assertAlmostEqual(result["thickness_mae_mm"], 0)
        self.assertIsNone(measure(a[:, :1], b[:, :1], 0.1))

    def test_reader_subject_weight(self):
        items = [
            (s, {"dice": d, "thickness_mae_mm": 0.1})
            for s, d in [("a", 0.2), ("a", 0.6), ("b", 1.0)]
        ]
        report = agreement("pair", items)
        self.assertAlmostEqual(report["dice"], 0.7)
        self.assertEqual(report["subjects"], 2)
        self.assertEqual(report["scans"], 3)

    def test_geometry_loss(self):
        width = torch.full((2, 30), 8.0)
        target = torch.zeros(2, 2, 30)
        p = torch.zeros_like(target, requires_grad=True)
        target[1] = torch.nan
        self.assertAlmostEqual(geometry_loss((p, p), target, width).item(), 0)
        loss = geometry_loss((p + 2, p + 2), target, width)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(p.grad[1].abs().sum().item(), 0)
        self.assertGreater(p.grad[0].abs().sum().item(), 0)

    def test_independent_weights(self):
        edges = np.array([[1.0, 1.0], [9.0, 9.0]])
        correction = np.array([[0.1, 0.1], [0.3, 0.3]])
        new = refine(edges, correction, 0.1, 0.5, 0, 1.0, center_weight=1.0)
        np.testing.assert_allclose(new.mean(0), 7.0)
        np.testing.assert_allclose(new[1] - new[0], 9.0)
        with self.assertRaises(ValueError):
            refine(edges, correction, 0.1, 0.5, 0, 1.0, center_weight=-1.0)

    def test_release(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = torch.load(root / "models/geometry.pt", map_location="cpu", weights_only=True)
        edges = np.array([[15.0, 25.0]] * 64).T
        strip = native_strip(np.ones((40, 64)), edges, 0.08)
        pred = offsets(load_model(checkpoint), torch.from_numpy(strip[None]))[0]
        out = refine(edges, pred, 0.08, **checkpoint["settings"])
        self.assertTrue((out[1] > out[0]).all())
