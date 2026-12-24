"""Full-frame multiscale far-wall localization."""

import torch
from torch import nn
from torch.nn import functional as F

from .farwall import HEIGHT, WIDTH, block


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("depth", torch.linspace(-1, 1, 64)[None, None, :, None])
        self.enc = nn.ModuleList([block(17, 16), block(16, 24), block(24, 40), block(40, 56)])
        self.lateral = nn.ModuleList(nn.Conv2d(c, 20, 1) for c in (16, 24, 40, 56))
        self.smooth = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(20, 20, 3, padding=1, bias=False), nn.BatchNorm2d(20), nn.SiLU()
            )
            for _ in self.enc
        )
        self.head = nn.Conv2d(20, 16, 1)

    def forward(self, image):
        if image.shape[1:] != (1, HEIGHT, WIDTH):
            raise ValueError("Expected full 256 x 320 frame")
        x = F.pixel_unshuffle(image * 4 - 2, 4)
        x = torch.cat([x, self.depth.expand(len(x), 1, -1, x.shape[-1])], 1)
        levels = []
        for i, encoder in enumerate(self.enc):
            x = encoder(F.max_pool2d(x, 2) if i else x)
            levels.append(self.lateral[i](x))
        p = self.smooth[-1](levels[-1])
        for i in (2, 1, 0):
            p = self.smooth[i](
                levels[i] + F.interpolate(p, scale_factor=2, mode="bilinear", align_corners=False)
            )
        return F.pixel_shuffle(self.head(p), 4)[:, 0]
