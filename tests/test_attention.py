import unittest
import torch
from src.attention_plus import BoundaryLoss
from src.engine import build_model


class AttentionTest(unittest.TestCase):
    def test_odd_shape_and_backward(self):
        model = build_model(dict(architecture="attention_resnet50_plus"), 2)
        logits = model(torch.rand(1, 1, 65, 97))
        self.assertEqual(tuple(logits.shape), (1, 2, 65, 97))
        target = torch.zeros(1, 65, 97, dtype=torch.long)
        target[:, 32:35] = 1
        target[:, :, :10] = -100
        loss = BoundaryLoss()(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.encoder[0][0].weight.grad.abs().sum().item(), 0)

    def test_ignore_and_alignment(self):
        target = torch.tensor([[[-100, 0, 1, 0], [-100, 0, 1, 0]]])
        logits = torch.stack([target==0,target==1],1).float()*6
        fn = BoundaryLoss()
        aligned = fn(logits, target)
        logits[:, 1, :, 0] = 100
        self.assertTrue(torch.allclose(aligned, fn(logits, target)))
        self.assertLess(aligned, fn(logits.flip(3), target))
        self.assertEqual(fn(logits, target.fill_(-100)).item(), 0)
