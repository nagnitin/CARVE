"""Masked ultrasound profile learning and observer consensus refinement."""

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from torch import nn
from torch.nn import functional as F

from .interfaces import Residual
from .observers import spread

DEPTH = 32


def encoder():
    return nn.Sequential(
        nn.Conv1d(2 * DEPTH, 40, 3, padding=1, bias=False),
        nn.BatchNorm1d(40),
        nn.SiLU(),
        *[Residual(40, d) for d in (1, 2, 4, 8)],
    )


def masked_input(strip, hidden):
    return torch.cat([torch.where(hidden, 0.0, strip * 2 - 1), hidden.float()], 1)


def reconstruct(model, strip, hidden):
    estimate = model(masked_input(strip, hidden)).sigmoid()
    return ((estimate - strip).abs() * hidden).sum() / hidden.sum().clamp_min(1)


def consensus(targets):
    """Equal reader weights after merging repeat sessions. Require two readers."""
    valid = torch.isfinite(targets).all(2, keepdim=True)
    paired = targets.masked_fill(~valid, torch.nan)
    readers = torch.stack([torch.nanmean(paired[:, :2], 1), paired[:, 2], paired[:, 3]], 1)
    multiple = torch.isfinite(readers[:, :, 0]).sum(1) >= 2
    mean = torch.nanmean(readers, dim=1).masked_fill(~multiple[:, None], torch.nan)
    return mean, spread(paired)


class ConsensusNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = encoder()
        self.head = nn.Sequential(
            nn.Conv1d(43, 40, 1),
            nn.SiLU(),
            Residual(40, 8),
            Residual(40, 4),
            Residual(40, 1),
            nn.Conv1d(40, 6, 1),
        )

    def forward(self, x):
        patch = x[:, :DEPTH]
        z = self.encoder(masked_input(patch, torch.zeros_like(patch, dtype=torch.bool)))
        width, sp, center = x[:, -3:].unbind(1)
        context = torch.stack([width, (sp - 0.075) * 40, (center - 0.6) * 6], 1)
        y = self.head(torch.cat([z, context], 1))
        shift = 0.08 * y[:, :2]
        delta = 0.5 * width[:, None] * torch.expm1(0.2 * y[:, 2:4].clamp(-5, 5))
        # Independent ordered predictions for A1 and the reader mean.
        predictions = torch.stack([shift - delta, shift + delta], 2)
        return predictions, F.softplus(y[:, 4:]) * 0.2


def objective(outputs, primary, mean, uncertainty, width, single=False):
    pred, dispersion = outputs
    known = torch.isfinite(uncertainty)
    u = torch.nan_to_num(uncertainty)
    reliability = (1 + u.mean(1) / 0.2).reciprocal().clamp_min(0.25)

    def boundary(p, y, weight):
        valid = torch.isfinite(y).all(1)
        t = torch.nan_to_num(y)
        error = F.smooth_l1_loss(p, t, beta=0.025, reduction="none").mean(1)
        hit = (width + torch.minimum(p[:, 1], t[:, 1]) - torch.maximum(p[:, 0], t[:, 0])).relu()
        area = 2 * width + p[:, 1] - p[:, 0] + t[:, 1] - t[:, 0]
        term = error + 0.4 * (1 - 2 * hit / area.clamp_min(0.001))
        return (term * valid * weight).sum() / valid.sum().clamp_min(1)

    main = boundary(pred[:, 0], primary, 1.0)
    if single:
        return main
    aux = boundary(pred[:, 1], mean, reliability)
    estimate = F.smooth_l1_loss(dispersion, u, beta=0.05, reduction="none")
    return main + 0.65 * aux + 0.3 * (estimate * known).sum() / known.sum().clamp_min(1)


@torch.inference_mode()
def estimates(model, inputs):
    model.eval()
    results = []
    for x in inputs.split(16):
        a, u = model(x)
        b, v = model(x.flip(-1))
        results.append(torch.cat([(a + b.flip(-1)).flatten(1, 2), u + v.flip(-1)], 1) * 0.5)
    return torch.cat(results).numpy()


def blend(pred, mix):
    """Reduce the influence of consensus as predicted reader differences increase."""
    if not 0 <= mix <= 1:
        raise ValueError("Invalid consensus fraction")
    fraction = mix / (1 + pred[:, 4:].mean(1, keepdims=True) / 0.2)
    return pred[:, :2] + fraction * (pred[:, 2:4] - pred[:, :2])


def profiles(image, edges, spacing):
    """Sample an original-resolution strip following the predicted centre."""
    h, w = image.shape
    if not np.isfinite(spacing) or spacing <= 0 or edges.shape != (2, w):
        raise ValueError("Invalid geometry")
    if not np.isfinite(edges).all() or (edges[0] >= edges[1]).any():
        raise ValueError("Invalid boundaries")
    center = edges.mean(0)
    y = center[None] + (np.arange(DEPTH)[:, None] - 15.5)
    pixels = map_coordinates(
        image, [y, np.broadcast_to(np.arange(w), y.shape)], order=1, mode="nearest"
    )
    return np.vstack(
        [pixels, (edges[1] - edges[0]) * spacing, np.full(w, spacing), center / h]
    ).astype("f")
