"""Training-only low-rank initialization for the foreground opacity decoder."""
import math
import torch
from torch.nn import functional as F


@torch.no_grad()
def pose_prior(clips,rank=12,side=16):
    # Uniform KTH backgrounds make horizontal medians a usable dark-foreground proxy.
    n,t,h,w = clips.shape
    x = clips.flatten(0,1)
    dark = (x.median(-1,keepdim=True).values-x).clamp_min(0)
    smooth = F.avg_pool2d(dark[:,None],3,stride=1,padding=1)[:,0]
    peak = smooth.amax((1,2),keepdim=True)
    support = smooth > (.35*peak).clamp_min(.065)
    def bounds(weights):
        cdf = weights.cumsum(-1)
        total = cdf[:,-1:]
        lo = (cdf < .025*total).sum(-1)
        hi = (cdf < .975*total).sum(-1)
        center = .5*(lo+hi)
        radius = (.65*(hi-lo+1)).clamp_min(2.)
        return center,radius
    cx,rx = bounds(support.sum(1))
    cy,ry = bounds(support.sum(2))
    axis = torch.linspace(-1,1,side)
    xx = 2*(cx[:,None]+rx[:,None]*axis)/(w-1)-1
    yy = 2*(cy[:,None]+ry[:,None]*axis)/(h-1)-1
    gx,gy = torch.broadcast_tensors(xx[:,None,:],yy[:,:,None])
    mask = F.grid_sample((dark/peak.clamp_min(.1)).clamp(0,1)[:,None],
                         torch.stack((gx,gy),-1),align_corners=True).reshape(n,t,side,side)
    good = (support.sum((1,2))>=6).reshape(n,t).float().mean(1)>=.8
    if good.sum()<=rank:
        raise ValueError("Too few usable training silhouettes to initialize video generator")
    aligned = mask[good].flatten(1)
    mean = aligned.mean(0)
    centered = aligned-mean
    # Small sample Gram matrix avoids forming a (T*H*W)^2 covariance.
    _,vectors = torch.linalg.eigh(centered @ centered.T)
    basis = vectors[:,-rank:].T @ centered / math.sqrt(len(centered)-1)
    signs = basis.gather(1,basis.abs().argmax(1,keepdim=True)).sign()
    return mean.reshape(t,side,side),(basis*signs).reshape(rank,t*side*side),int(good.sum())
