import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.cache_profiles import digest
from scripts.predict_consensus import predict
from scripts.pretrain_ultrasound import patches, split_digest
from src.consensus import (
    ConsensusNet,
    blend,
    consensus,
    encoder,
    masked_input,
    objective,
    profiles,
)


class ConsensusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.models = Path(__file__).resolve().parents[1] / "models"

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_hidden_pixels_removed(self):
        x, hidden = patches(torch.full((3, 256, 320), 255, dtype=torch.uint8))
        self.assertEqual(x.shape, (3, 32, 320))
        other = x.clone()
        other[hidden] = 0
        torch.testing.assert_close(masked_input(x, hidden), masked_input(other, hidden))
        self.assertNotEqual(split_digest(["a", "b"]), split_digest(["a", "c"]))

    def test_equal_reader_votes(self):
        y = torch.full((1, 4, 2, 3), torch.nan)
        y[0, 0] = 0.0
        y[0, 1] = 2.0
        y[0, 2, :, 0] = 5.0
        y[0, 3, 0, 1] = 4.0
        target, u = consensus(y)
        torch.testing.assert_close(target[0, :, 0], torch.tensor([3.0, 3.0]))
        torch.testing.assert_close(u[0, :, 0], torch.tensor([4.0, 4.0]))
        self.assertTrue(target[:, :, 1:].isnan().all())
        self.assertTrue(u[:, :, 1:].isnan().all())

    def test_uncertain_columns(self):
        pred = np.zeros((1, 6, 2))
        pred[:, 2:4] = 1
        pred[:, 4:, 1] = 0.2
        np.testing.assert_allclose(blend(pred, 0.5)[0, 0], [0.5, 0.25])
        with self.assertRaises(ValueError):
            blend(pred, 1.2)

    def test_missing_readers(self):
        x = torch.rand(2, 35, 64)
        x[:, -3] = 0.7
        model = ConsensusNet()
        p, u = model(x)
        self.assertTrue((0.7 + p[:, :, 1] - p[:, :, 0] > 0).all())
        a = torch.zeros_like(u)
        absent = torch.full_like(a, torch.nan)
        loss = objective((p, u), a, absent, absent, x[:, -3])
        torch.testing.assert_close(loss, objective((p, u), a, absent, absent, x[:, -3], True))
        loss.backward()
        self.assertTrue(torch.isfinite(model.encoder[0].weight.grad).all())

    def test_profiles(self):
        im = np.tile(np.arange(50, dtype="f")[:, None], (1, 8))
        edges = np.tile([[16.0], [24.0]], (1, 8))
        data = profiles(im, edges, 0.08)
        np.testing.assert_allclose(data[:32, 0], np.arange(32) + 4.5)
        with self.assertRaises(ValueError):
            profiles(im, edges[::-1], 0.08)

    def test_release(self):
        checkpoint = torch.load(self.models / "consensus.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["encoder"], digest(self.models / "encoder.pt"))
        ssl = torch.load(self.models / "encoder.pt", map_location="cpu", weights_only=True)
        self.assertNotIn("train_cases", ssl)
        encoder().load_state_dict(ssl["encoder"])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "case"
            x = np.random.default_rng(7).normal(size=(464, 618)).astype("f")
            predict(x, 0.075, self.models, out)
            with Image.open(out / "mask.png") as mask:
                self.assertEqual(mask.size, (618, 464))
            table = np.loadtxt(out / "interfaces.csv", delimiter=",", skiprows=1)
            self.assertEqual(table.shape, (618, 8))
            self.assertTrue((table[:, 2] > table[:, 1]).all())
            self.assertTrue((table[:, 5] > table[:, 4]).all())
            self.assertTrue((table[:, 6:] >= 0).all())
