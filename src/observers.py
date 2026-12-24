"""Full-width image profiles and manual reader supervision for CUBS."""
import io
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d
import torch
from torch import nn
from torch.nn import functional as F
from .preprocess import wall
from .interfaces import Residual

READERS=('Manual-A1',"Manual-A1'",'Manual-A2','Manual-A3')
STEP=.0375
RADIUS=24
SAMPLES=2*RADIUS+1


def annotations(z,root,row,origin):
    """Return only paired in-span coordinates. Never impute unavailable readers."""
    h,w=row['shape']
    edges=np.full((len(READERS),2,w),np.nan,dtype='f')
    for i,reader in enumerate(READERS):
        prefix=root+'SEGMENTATIONS/'+reader+'/'+row['case']
        try:
            lines=[np.loadtxt(io.BytesIO(z.read(prefix+'-'+name+'.txt')))-origin
                   for name in ('LI','MA')]
            domain=(wall(*lines,(h,w))>=0).any(0)
        except (KeyError,ValueError):
            if i==0:
                raise
            continue
        for j,line in enumerate(lines):
            if line[0,0]>line[-1,0]:
                line=line[::-1]
            edges[i,j,domain]=np.interp(np.where(domain)[0],*line.T)
    return edges


def highres(image,bounds,spacing):
    """Sample both interfaces at every original column, in physical units."""
    h,w=image.shape
    if bounds.shape!=(2,w) or not np.isfinite(spacing) or spacing<=0:
        raise ValueError('Invalid bounds or calibration')
    y=bounds[:,None]+np.arange(-RADIUS,RADIUS+1)[None,:,None]*STEP/spacing
    x=np.broadcast_to(np.arange(w),y.shape)
    intensities=map_coordinates(image,[y,x],order=1,mode='nearest').reshape(-1,w)
    thickness=(bounds[1]-bounds[0])*spacing
    context=np.stack([thickness, (bounds.mean(0)/h-.6)*6,
                      np.full(w,(spacing-.075)*40), np.full(w,float(w==800))])
    return np.vstack([intensities,context]).astype('f')


def spread(edges):
    """Mean pairwise absolute distance in mm between distinct readers.

    Combine the two A1 sessions before calculating between-reader variation.
    """
    a1=torch.nanmean(edges[:,:2],dim=1)
    a2,a3=edges[:,2],edges[:,3]
    pairs=torch.stack([(a1-a2).abs(),(a1-a3).abs(),(a2-a3).abs()],1)
    return torch.nanmean(pairs,dim=1)


class ObserverNet(nn.Module):
    """Shared full-width encoder and session-specific ordered interface estimates."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv1d(2*SAMPLES+4,64,5,stride=2,padding=2,bias=False),
            nn.BatchNorm1d(64),nn.SiLU(),
            *[Residual(64,d) for d in (1,2,4,8,2)],
            nn.Conv1d(64,20,1))

    def forward(self,x):
        n,_,w=x.shape
        # Two adjacent column outputs per encoded position.
        y=self.encoder(x).reshape(n,10,2,-1).transpose(2,3).reshape(n,10,-1)[:,:,:w]
        shift,scale=y[:,:4]*.08,y[:,4:8]
        thickness=x[:,2*SAMPLES,None].clamp_min(.02)
        change=thickness*torch.expm1(.25*scale.clamp(-4,4))*.5
        offsets=torch.stack([shift-change,shift+change],dim=2)
        uncertainty=F.softplus(y[:,8:])*.20
        return offsets,uncertainty


def observer_loss(pred,uncertainty,target,disagreement,multi=True):
    """Robust displacement and reader disagreement losses in millimetres."""
    valid=torch.isfinite(target).all(2,keepdim=True)
    truth=torch.nan_to_num(target)
    # Smooth MAE approximates the local area of the symmetric difference.
    errors=F.smooth_l1_loss(pred,truth,reduction='none',beta=.025)
    known=torch.isfinite(disagreement)
    measured=torch.nan_to_num(disagreement)
    weight=(1/(1+measured/.25)).clamp_min(.3) if multi else torch.ones_like(measured)
    mask=valid*weight[:,None]
    terms=(errors*mask).sum((0,2,3))/mask.sum((0,2,3)).clamp_min(1)
    if not multi:
        return terms[0]
    aux=F.smooth_l1_loss(uncertainty,measured,reduction='none',beta=.05)
    dispersion=(aux*known).sum()/known.sum().clamp_min(1)
    return terms[0]+.25*terms[1]+.25*terms[2]+.12*terms[3]+.3*dispersion


@torch.inference_mode()
def predict_offsets(model,x):
    model.eval()
    predictions=[]
    for batch in x.split(24):
        a,u=model(batch)
        b,v=model(batch.flip(-1))
        predictions.append(torch.cat([(a[:,0]+b[:,0].flip(-1))*.5,
                                      (u+v.flip(-1))*.5],1))
    return torch.cat(predictions).numpy()


def load_reader(checkpoint):
    model=ObserverNet()
    model.load_state_dict(checkpoint['model'])
    return model.eval()


def refine(base,pred,spacing,weight,sigma,scale,center_weight=None):
    """Blend corrections, smooth along the vessel and adjust wall thickness."""
    if not 0<=weight<=1 or scale<=0 or sigma<0 or spacing<=0:
        raise ValueError('Invalid decoder parameters')
    edges=base+weight*pred[:2]/spacing
    if center_weight is not None:
        if not 0 <= center_weight <= 1:
            raise ValueError('Invalid centre weight')
        edges += (center_weight-weight)*pred[:2].mean(axis=0)/spacing
    if sigma:
        edges=gaussian_filter1d(edges,sigma,axis=-1,mode='nearest')
    center=edges.mean(axis=0)
    return center+scale*(edges-center)
