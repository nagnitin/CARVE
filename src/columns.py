"""Direct column-wise interface estimation from one ultrasound image."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

HEIGHT, WIDTH = 512, 256
TOP, BOTTOM = 128, 480
STRIDE_Y, STRIDE_X = 8, 4


def prepare_image(image):
    scaled = Image.fromarray(image.astype("f")).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return np.rint(255 * np.asarray(scaled)[TOP:BOTTOM]).clip(0, 255).astype("uint8")


def patch_grid(x):
    n, h, w = x.shape
    if (h, w) != (BOTTOM - TOP, WIDTH):
        raise ValueError("Unexpected image size")
    return (
        x.reshape(n, h // STRIDE_Y, STRIDE_Y, w // STRIDE_X, STRIDE_X)
        .permute(0, 1, 3, 2, 4)
        .flatten(3)
    )


class Mixer(nn.Module):
    """Mix nearby depth and lateral tokens using a local spatial filter."""

    def __init__(self, dim, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        return F.gelu(x + self.layers(x))


class ColumnTransformer(nn.Module):
    """One depth distribution per strip and a joint sequence of ordered boundaries."""

    def __init__(self):
        super().__init__()
        depth = (torch.arange((BOTTOM - TOP) // STRIDE_Y) + 0.5) * STRIDE_Y - 0.5
        self.register_buffer("anchors", depth[None, :, None])
        self.patch = nn.Linear(STRIDE_X * STRIDE_Y + 1, 32)
        self.mix = nn.Sequential(*[Mixer(32, d) for d in (1, 2, 4, 1)])
        self.vote = nn.Linear(32, 3)
        self.embed = nn.Linear(36, 64)
        self.context = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    64, 4, 128, dropout=0.08, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.position = nn.Parameter(torch.randn(1, WIDTH // STRIDE_X, 64) * 0.02)
        self.refine = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 2))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x):
        grid = patch_grid(x * 4 - 2)
        depth = ((self.anchors - 176) / 90).expand(grid.shape[:3])
        token = self.patch(torch.cat([grid, depth[..., None]], -1))
        token = self.mix(token.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        scores, delta, scale = self.vote(token).unbind(-1)
        centers = self.anchors + STRIDE_Y * delta
        half = F.softplus(scale + 1.5) * 3 + 0.25
        # Emphasize the dominant location without forcing all mass onto a grid point.
        weights = (scores * 1.5).softmax(1)
        y = (centers * weights).sum(1)
        radius = (half * weights).sum(1)
        evidence = (token * weights[..., None]).sum(1)
        geometry = torch.stack(
            [
                (y - 176) / 90,
                radius / 6,
                weights.amax(1),
                (weights * (centers - y[:, None]).abs()).sum(1) / 20,
            ],
            -1,
        )
        columns = self.embed(torch.cat([evidence, geometry], -1)) + self.position
        for layer in self.context:
            columns = layer(columns)
        shift, stretch = self.refine(columns).unbind(-1)
        y = y + shift * 3
        radius = radius * torch.exp(0.3 * stretch.clamp(-4, 4))
        edges = torch.stack([y - radius, y + radius], 1)
        local = torch.stack([centers - half, centers + half], 1)
        return edges, scores, local


def loss(outputs, labels, anchors):
    edges, scores, local = outputs
    valid = torch.isfinite(labels).all(1)
    y = torch.nan_to_num(labels)
    center = y.mean(1, keepdim=True)
    prob = (-0.5 * ((anchors - center) / 5.0) ** 2).softmax(1)
    selection = -(prob * scores.log_softmax(1)).sum(1)
    local_error = F.smooth_l1_loss(
        local, y[:, :, None].expand_as(local), beta=1.0, reduction="none"
    )
    candidate = (prob * local_error.mean(1)).sum(1)
    error = F.smooth_l1_loss(edges, y, beta=0.5, reduction="none").mean(1)
    intersection = (
        torch.minimum(edges[:, 1], y[:, 1]) - torch.maximum(edges[:, 0], y[:, 0])
    ).relu()
    total = edges[:, 1] - edges[:, 0] + y[:, 1] - y[:, 0]
    dice = 2 * intersection / total.clamp_min(0.01)
    # Bound gradients from large initial localization errors.
    cost = selection + 0.20 * candidate + 0.55 * torch.log1p(error) + 1.6 * (1 - dice)
    return (cost * valid).sum() / valid.sum().clamp_min(1)


def native_edges(pair, shape):
    h, w = shape
    x = (np.arange(w) + 0.5) * pair.shape[1] / w - 0.5
    return np.stack(
        [np.interp(x, np.arange(len(row)), row + TOP + 0.5) * h / HEIGHT - 0.5 for row in pair]
    )
