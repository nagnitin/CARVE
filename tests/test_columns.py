import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.compare_columns import match
from scripts.predict_columns import predict_scan
from scripts.select_columns import calibrate
from src.columns import ColumnTransformer, loss, native_edges, patch_grid, prepare_image


class ColumnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_grid(self):
        img = prepare_image(np.ones((200, 300), dtype="f"))
        self.assertEqual(img.shape, (352, 256))
        self.assertTrue((img == 255).all())
        x = torch.arange(img.size).reshape(1, *img.shape)
        tokens = patch_grid(x)
        self.assertEqual(tokens.shape, (1, 44, 64, 32))
        torch.testing.assert_close(tokens[0, 1, 2], x[0, 8:16, 8:12].flatten())
        with self.assertRaises(ValueError):
            patch_grid(x[:, :-1])

    def test_order_and_unknown_columns(self):
        model = ColumnTransformer()
        outputs = model(torch.rand(2, 352, 256))
        edges = outputs[0]
        self.assertEqual(edges.shape, (2, 2, 64))
        self.assertTrue((edges[:, 0] < edges[:, 1]).all())
        labels = torch.full_like(edges, float("nan"))
        self.assertEqual(loss(outputs, labels, model.anchors).item(), 0)
        labels[:, :, :8] = torch.tensor([125.0, 138.0])[None, :, None]
        cost = loss(outputs, labels, model.anchors)
        edges.retain_grad()
        cost.backward()
        self.assertTrue(torch.isfinite(model.patch.weight.grad).all())
        self.assertEqual(edges.grad[:, :, 8:].abs().sum().item(), 0)

    def test_pixel_centers(self):
        pair = np.array([[1.0, 3.0], [5.0, 7.0]])
        edges = native_edges(pair, (256, 4))
        np.testing.assert_allclose(edges[0], [64.25, 64.5, 65.0, 65.25])
        np.testing.assert_allclose(edges[1] - edges[0], 2)
        calibrated = calibrate(pair[None], 0, 1.5, 0.5)[0]
        np.testing.assert_allclose(calibrated, [[0.5, 2.5], [6.5, 8.5]])

    def test_matching(self):
        row = {"case": "a", "subject": "one"}
        self.assertEqual(match([row], [row]), {"a": row})
        for scores in ([], [row, row], [dict(row, subject="two")], [dict(row, case="b")]):
            with self.assertRaises(ValueError):
                match([row], scores)

    def test_released_model(self):
        scan = np.arange(96 * 108, dtype="f").reshape(96, 108)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "prediction"
            checkpoint = Path(__file__).resolve().parents[1] / "models" / "columns.pt"
            predict_scan(scan, checkpoint, out)
            with Image.open(out / "wall.png") as im:
                self.assertEqual(np.array(im).shape, scan.shape)
            data = np.loadtxt(out / "edges.csv", delimiter=",", skiprows=1)
            self.assertEqual(data.shape, (108, 3))
            self.assertTrue((data[:, 2] > data[:, 1]).all())
            with self.assertRaises(ValueError):
                predict_scan(scan[:, :, None], checkpoint, out)
