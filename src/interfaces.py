"""Locate the far wall from the image and sample calibrated intensity profiles."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d, median_filter, map_coordinates

from .farwall import FarWall
from .preprocess import normalize_image

STEP = .075  # mm per vertical sample
WIDTH = 320


def locator(path):
    model = FarWall()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def locate(model, batch):
    x = torch.as_tensor(batch).float()[:, None] / 255
    a, b = model(torch.cat([x, x.flip(3)])).chunk(2)
    return ((a + b.flip(2)) * .5).sigmoid().numpy()


def profiles(image, probability, spacing):
    """No reference coordinates, masks or annotation spans enter this function."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Expected positive mm per pixel')
    h, w = image.shape
    p = gaussian_filter1d(probability, 3, axis=1)
    peak = median_filter(p.argmax(0), size=11, mode='nearest')
    y = np.arange(len(p))[:, None]
    weights = p**3 * (np.abs(y - peak) <= 8)
    center = (y*weights).sum(0) / np.maximum(weights.sum(0), 1e-12)
    center = np.where(weights.sum(0)>1e-9, center, peak)
    center = gaussian_filter1d(center, 2)
    x = (np.arange(WIDTH)+.5)*w/WIDTH - .5
    anchor = (center+.5)*h/len(p) - .5
    grid = anchor[None,:] + np.arange(-24,25)[:,None]*STEP/spacing
    scan = gaussian_filter1d(image, .8, axis=1)
    strip = map_coordinates(scan, [grid, np.broadcast_to(x,grid.shape)], order=1,mode='nearest')
    prior = map_coordinates(probability, [(grid+.5)*len(p)/h-.5,
                            np.broadcast_to(np.arange(WIDTH),grid.shape)],order=1,mode='nearest')
    context = np.stack([(anchor/h-.6)*6, np.full(WIDTH, (spacing-.075)*40),
                        np.full(WIDTH, float(w==800)), np.gradient(anchor)*spacing/STEP])
    return np.vstack([strip,prior,context]).astype('f'), anchor.astype('f')


def native_columns(values, width):
    return np.interp((np.arange(width)+.5)*WIDTH/width-.5, np.arange(WIDTH), values)


def boundaries(offsets, anchor, spacing, width):
    return np.stack([native_columns(anchor + side*STEP/spacing, width) for side in offsets])


def rasterize(bounds, height):
    y = np.arange(height)[:, None]
    return (y >= bounds[0]) & (y <= bounds[1])


class Residual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(channels,channels,5,padding=2*dilation,dilation=dilation,bias=False),
            nn.BatchNorm1d(channels),nn.SiLU(),nn.Dropout1d(.07),
            nn.Conv1d(channels,channels,1,bias=False),nn.BatchNorm1d(channels))

    def forward(self,x):
        return F.silu(x+self.net(x))


class Interfaces(nn.Module):
    """Regress a center shift and a strictly positive thickness in profile units."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(102,64,1,bias=False),nn.BatchNorm1d(64),nn.SiLU(),
                               *[Residual(64,d) for d in (1,2,4,2,1)],
                               nn.Conv1d(64,2,1))

    def forward(self,features):
        center,scale=self.net(features).unbind(1)
        half=F.softplus(scale+5.)
        return torch.stack([center-half,center+half],1)


class EdgeReader(nn.Module):
    """Use grayscale and depth derivatives without the locator probability channels."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(101,96,3,padding=1,bias=False),nn.BatchNorm1d(96),nn.SiLU(),
                               *[Residual(96,d) for d in (1,2,4,8,2,1)],
                               nn.Conv1d(96,2,1))

    def forward(self,features):
        x=features[:,:49]
        gradient=x[:,1:]-x[:,:-1]
        center,scale=self.net(torch.cat([x,gradient,features[:,-4:]],1)).unbind(1)
        half=F.softplus(scale+5.)
        return torch.stack([center-half,center+half],1)


def shift_profiles(x, shift):
    """Move the sampling origin in depth, using constant extension at both ends."""
    index=(torch.arange(49)[None,:]+shift[:,None]).clamp(0,48)
    shifted=x.clone()
    shifted[:,:49]=torch.gather(x[:,:49],1,index[:,:,None].expand(-1,-1,x.shape[2]))
    return shifted


def boundary_loss(pred, target):
    valid=torch.isfinite(target).all(1)
    target=torch.nan_to_num(target)
    # Linear tails limit the influence of missed localizations.
    error=F.smooth_l1_loss(pred,target,beta=.35,reduction='none').mean(1)
    top=torch.maximum(pred[:,0],target[:,0])
    bottom=torch.minimum(pred[:,1],target[:,1])
    total=pred[:,1]-pred[:,0]+target[:,1]-target[:,0]
    overlap=2*(bottom-top).relu()/total.clamp_min(1e-5)
    return ((error+4*(1-overlap))*valid).sum()/valid.sum().clamp_min(1)
