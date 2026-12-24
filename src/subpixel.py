"""Native-pixel sampling and continuous boundary refinement."""

import numpy as np
import torch
from torch import nn

from .interfaces import Residual

RADIUS = 16
DEPTH = 2 * RADIUS + 1


def native_strip(image, edges, spacing):
    """Keep original rows at every x. Store fractional anchor phase separately."""
    h, w = image.shape
    if (
        edges.shape != (2, w)
        or not np.isfinite(edges).all()
        or (edges[1] <= edges[0]).any()
        or not np.isfinite(spacing)
        or spacing <= 0
    ):
        raise ValueError("Invalid boundaries or calibration")
    centers = np.rint(edges).astype(int)
    y = centers[:, None] + np.arange(-RADIUS, RADIUS + 1)[None, :, None]
    pixels = image[y.clip(0, h - 1), np.arange(w)].reshape(-1, w)
    return np.vstack([pixels, edges - centers, edges[1] - edges[0], np.full(w, spacing)]).astype(
        "f"
    )


def sample(pixels, phase, steps):
    """Differentiable linear interpolation in depth at fixed native columns."""
    y = (RADIUS + phase[:, :, None] + steps[None, None, :, None]).clamp(0, DEPTH - 1)
    i = y.long().clamp_max(DEPTH - 2)
    return torch.lerp(pixels.gather(2, i), pixels.gather(2, i + 1), y - i)


def displace(thickness, params, factor):
    shift, scale = params.unbind(1)
    change = 0.5 * thickness * torch.expm1(factor * 0.18 * scale.clamp(-5, 5))
    return torch.stack([factor * shift - change, factor * shift + change], 1)


def stage(channels, width, dilations):
    return nn.Sequential(
        nn.Conv1d(channels, width, 1, bias=False),
        nn.BatchNorm1d(width),
        nn.SiLU(),
        *[Residual(width, d) for d in dilations],
        nn.Conv1d(width, 2, 1),
    )


class SubpixelNet(nn.Module):
    """Localize on wide profiles then resample LI and MA at half-pixel steps."""

    def __init__(self):
        super().__init__()
        self.register_buffer("wide", torch.arange(-12.0, 13.0))
        self.register_buffer("fine", torch.arange(-4.0, 4.1, 0.5))
        self.coarse = stage(52, 40, (1, 4, 16, 8))
        self.refiner = stage(68, 32, (1, 2, 4, 1))

    def forward(self, x):
        n, _, w = x.shape
        pixels = x[:, :-4].reshape(n, 2, DEPTH, w)
        phase = x[:, -4:-2]
        thickness, spacing = x[:, -2], x[:, -1]
        context = torch.stack([thickness * spacing, (spacing - 0.075) * 40], 1)
        wide = sample(pixels, phase, self.wide).flatten(1, 2)
        first = displace(thickness, self.coarse(torch.cat([wide, context], 1)), 1.0)
        zoom = sample(pixels, phase + first, self.fine)
        gradients = zoom.diff(dim=2) * 5
        width = thickness + first[:, 1] - first[:, 0]
        detail = torch.cat(
            [
                zoom.flatten(1, 2),
                gradients.flatten(1, 2),
                (width * spacing)[:, None],
                context[:, 1:],
            ],
            1,
        )
        last = first + displace(width, self.refiner(detail), 0.5)
        return first, last


def objective(outputs, target, thickness):
    """Robust subpixel regression plus continuous strip overlap, equal scan weights."""
    valid = torch.isfinite(target).all(1)
    y = torch.nan_to_num(target)

    def cost(pred):
        err = nn.functional.smooth_l1_loss(pred, y, beta=0.3, reduction="none").mean(1)
        overlap = (
            thickness + torch.minimum(pred[:, 1], y[:, 1]) - torch.maximum(pred[:, 0], y[:, 0])
        ).relu()
        total = 2 * thickness + pred[:, 1] - pred[:, 0] + y[:, 1] - y[:, 0]
        per_column = err + 5 * (1 - 2 * overlap / total.clamp_min(0.01))
        return ((per_column * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()

    return 0.35 * cost(outputs[0]) + cost(outputs[1])


@torch.inference_mode()
def offsets(model, x, *, include_coarse=False):
    """Average mirror predictions in native coordinates and return offsets in mm."""
    model.eval()
    result = []
    for a in x.split(16):
        p = torch.stack(model(a))
        q = torch.stack(model(a.flip(-1))).flip(-1)
        result.append(0.5 * (p + q) * a[:, -1:])
    both = torch.cat(result, dim=1).numpy()
    return both if include_coarse else both[1]


def geometry_loss(outputs, target, thickness):
    """Match scan-level overlap and separate centre and log-thickness errors."""
    valid = torch.isfinite(target).all(1)
    truth = torch.nan_to_num(target)
    width = (thickness + truth[:, 1] - truth[:, 0]).clamp_min(0.1)
    count = valid.sum(1).clamp_min(1)

    def cost(raw):
        pred = nn.functional.avg_pool1d(raw, 17, 1, 8, count_include_pad=False)
        estimated = (thickness + pred[:, 1] - pred[:, 0]).clamp_min(0.1)
        intersection = (
            thickness
            + torch.minimum(pred[:, 1], truth[:, 1])
            - torch.maximum(pred[:, 0], truth[:, 0])
        ).relu()
        area = ((estimated + width) * valid).sum(1)
        dice_loss = 1 - (2 * (intersection * valid).sum(1) + 1e-5) / (area + 1e-5)
        center = (pred - truth).mean(1) / width.clamp_min(4)
        ratio = torch.log(estimated / width)
        penalty = torch.stack([center, 0.5 * ratio], dim=1)
        robust = nn.functional.smooth_l1_loss(
            penalty, torch.zeros_like(penalty), beta=0.04, reduction="none"
        ).sum(1)
        return (dice_loss + 0.5 * (robust * valid).sum(1) / count).mean()

    return cost(outputs[1]) + 0.25 * cost(outputs[0])


def load_model(bundle):
    model = SubpixelNet()
    model.load_state_dict(bundle["model"])
    return model.eval()
