"""Binary CUBS far-wall segmentation with gated dense decoder skips."""
import torch
from torch import nn
from torch.nn import functional as F
from .training import DiceCELoss


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class GatedNode(nn.Module):
    def __init__(self, width, deeper, count):
        super().__init__()
        self.up = nn.ConvTranspose2d(deeper, width, 2, stride=2)
        self.skip = nn.Conv2d(count*width, width, 1)
        self.gate = nn.Sequential(nn.ReLU(), nn.Conv2d(width, 1, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(block((count+1)*width, width), block(width, width))

    def forward(self, previous, deep):
        skip = torch.cat(previous, dim=1)
        up = self.up(deep)
        alpha = self.gate(self.skip(skip) + up)
        return self.fuse(torch.cat([skip*alpha, up], dim=1))


class AttentionResNet50PlusPlus(nn.Module):
    out_ch = 2

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50
        # Small ultrasound batches make batch statistics unreliable.
        net = resnet50(weights=None, norm_layer=lambda c: nn.GroupNorm(32, c))
        self.encoder = nn.ModuleList([
            nn.Sequential(net.conv1, net.bn1, net.relu),
            nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3, net.layer4])
        widths = [32, 48, 96, 160, 256]
        self.project = nn.ModuleList(nn.Conv2d(c, d, 1) for c, d in
                                     zip([64, 256, 512, 1024, 2048], widths))
        self.nodes = nn.ModuleDict({
            f'{i}_{j}': GatedNode(widths[i], widths[i+1], j)
            for j in range(1, 5) for i in range(5-j)})
        self.detail = block(1, 16)
        self.final = GatedNode(16, widths[0], 1)
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, image):
        h, w = image.shape[-2:]
        image = F.pad(image, (0, -w % 32, 0, -h % 32))
        x = image.repeat(1, 3, 1, 1)
        grid = []
        for stage, project in zip(self.encoder, self.project):
            x = stage(x)
            grid.append([project(x)])
        for j in range(1, 5):
            for i in range(5-j):
                grid[i].append(self.nodes[f'{i}_{j}'](grid[i], grid[i+1][j-1]))
        features = self.final([self.detail(image)], grid[0][-1])
        return self.head(features)[..., :h, :w]


class BoundaryLoss(nn.Module):
    """Dice + weighted CE + soft Dice on adjacent-pixel transitions."""
    def __init__(self):
        super().__init__()
        self.region = DiceCELoss()

    def forward(self, logits, target):
        prob = logits.softmax(1)[:, 1]
        valid = target != -100
        truth = (target == 1).float()
        intersection = total = 0.
        for axis in (1, 2):
            # Ignore both ends of edges crossing an annotation or padding limit.
            pair = valid.narrow(axis, 1, valid.size(axis)-1) & valid.narrow(axis, 0, valid.size(axis)-1)
            p = prob.diff(dim=axis).abs()*pair
            t = truth.diff(dim=axis).abs()*pair
            intersection = intersection + (p*t).sum((1, 2))
            total = total + (p+t).sum((1, 2))
        edge = 1 - ((2*intersection+1)/(total+1)).mean()
        return .8*self.region(logits, target) + .2*edge
