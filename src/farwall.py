"""CUBS far-wall model. Only image intensity and grid position enter the network."""
import torch
from torch import nn
from torch.nn import functional as F

HEIGHT, WIDTH = 256, 320
TOP = 64


def block(n, m):
    return nn.Sequential(nn.Conv2d(n, m, 3, padding=1, bias=False), nn.BatchNorm2d(m), nn.SiLU(),
                         nn.Conv2d(m, m, 3, padding=1, bias=False), nn.BatchNorm2d(m), nn.SiLU())


class FarWall(nn.Module):
    """Retain subpixel detail in channels while learning from the full scan width."""
    def __init__(self):
        super().__init__()
        self.register_buffer('depth', torch.linspace(-1,1,48)[None,None,:,None])
        self.enc1 = block(17,24)
        self.enc2 = block(24,40)
        self.enc3 = block(40,64)
        self.bridge = block(64,96)
        self.dec3 = block(96+64,64)
        self.dec2 = block(64+40,40)
        self.dec1 = block(40+24,32)
        self.head = nn.Conv2d(32,16,1)

    @staticmethod
    def join(low, skip):
        return torch.cat([F.interpolate(low,scale_factor=2,mode='bilinear',align_corners=False),skip],1)

    def forward(self, image):
        if image.shape[1:] != (1,HEIGHT,WIDTH):
            raise ValueError('Expected N x 1 x 256 x 320')
        x = F.pixel_unshuffle(4*image[:,:,TOP:]-2,4)
        d = self.depth.expand(len(x),1,-1,x.shape[-1])
        a = self.enc1(torch.cat([x,d],1))
        b = self.enc2(F.max_pool2d(a,2))
        c = self.enc3(F.max_pool2d(b,2))
        z = self.bridge(F.max_pool2d(c,2))
        z = self.dec3(self.join(z,c))
        z = self.dec2(self.join(z,b))
        z = self.dec1(self.join(z,a))
        scores = F.pixel_shuffle(self.head(z),4)[:,0].float()
        return F.pad(scores,(0,0,TOP,0),value=-30.)


def objective(logits, mask):
    """255 marks unknowns. Values 0..254 encode fractional wall occupancy."""
    valid = mask != 255
    target = torch.where(valid,mask,0).float()/254
    p = logits.sigmoid()*valid
    dims = (1,2)
    dice = (2*(p*target).sum(dims)+1)/((p+target).sum(dims)+1)
    bce = F.binary_cross_entropy_with_logits(logits,target,reduction='none',
                                              pos_weight=logits.new_tensor(5.))
    # Compete along depth within each labelled column, suppressing distant peaks.
    mass = target.sum(1)
    distribution = target / mass[:,None,:].clamp_min(1e-6)
    ce = -(distribution*logits.log_softmax(1)).sum(1)
    return (.65*(1-dice.mean()) + .20*(ce*(mass>0)).sum()/(mass>0).sum().clamp_min(1)
            + .4*(bce*valid).sum()/valid.sum().clamp_min(1))


def decode(logits, mode):
    """Return probabilities without access to reference columns or masks."""
    if mode=='raw':
        return logits.sigmoid()
    if mode!='band':
        raise ValueError(mode)
    # Local lateral consensus limits isolated false positives outside the likely band.
    smooth = F.avg_pool2d(logits[:,None],(3,13),stride=1,padding=(1,6),
                          count_include_pad=False)[:,0]
    peak = smooth.argmax(1,keepdim=True)
    y = torch.arange(HEIGHT,device=logits.device)[None,:,None]
    return logits.sigmoid()*((y-peak).abs()<=8)
