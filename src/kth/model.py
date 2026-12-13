"""One forward pass maps one Gaussian latent to an ordered grayscale clip."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.kth.pose import pose_prior


def place_sprite(sprite, x, y):
    """Separable bilinear sampling with zero padding and aligned corners.

    x and y contain one source coordinate per output column and row, respectively.
    The two matrix products have native MPS gradients for both texture and position.
    """
    def weights(axis, length):
        positions = (axis+1)*((length-1)/2)
        indices = torch.arange(length,device=axis.device,dtype=axis.dtype)
        return (1-(positions.unsqueeze(-1)-indices).abs()).clamp_min(0)
    wx = weights(x,sprite.shape[-1])
    wy = weights(y,sprite.shape[-2])
    return (wy[:,None] @ sprite) @ wx[:,None].transpose(-1,-2)


class VideoGenerator(nn.Module):
    def __init__(self,size,frames,latent=64):
        super().__init__()
        self.size,self.frames,self.latent = size,frames,latent
        self.keys = frames//2
        self.register_buffer("mean_pose",torch.full((frames,16,16),.4))
        self.register_buffer("pose_basis",torch.zeros(12,frames*16*16))
        self.pose_coefficients = nn.Linear(latent,12)
        self.stem = nn.Linear(latent,16*8*8)
        self.motion = nn.Linear(latent,self.keys*8*8*8)
        # Temporal convolution on coarse features, shared at every spatial site.
        self.temporal = nn.Conv2d(8,16,(3,1),padding=(1,0))
        # Coarse background and a latent-dependent trajectory exploit the static KTH cameras.
        self.background = nn.Linear(latent,8*8)
        self.illumination = nn.Linear(latent,1)
        nn.init.normal_(self.background.weight,std=.018)
        nn.init.normal_(self.illumination.weight,std=.035)
        nn.init.zeros_(self.illumination.bias)
        self.trajectory = nn.Linear(latent,6)
        axis = torch.linspace(-1,1,size//2)
        edge = (1-axis.abs().pow(4)).clamp_min(0)
        self.register_buffer("feather",edge[:,None]*edge[None,:])
        self.register_buffer("axis",torch.linspace(-1,1,size))
        layers = []
        width = 16
        for out in ([12] if size==32 else [16,8]):
            layers.extend([nn.Upsample(scale_factor=2),nn.Conv2d(width,out,3,padding=1),
                           nn.GroupNorm(4,out),nn.SiLU()])
            width = out
        self.decode = nn.Sequential(*layers,nn.Conv2d(width,2,3,padding=1),nn.Sigmoid())

    @torch.no_grad()
    def initialize_background(self,clips):
        # Fixed training-only initialization separates global luminance from foreground contrast.
        mean,basis,_ = pose_prior(clips)
        self.mean_pose.copy_(mean)
        self.pose_basis.copy_(basis)
        # Suppress stationary person ghosts in the background initialization.
        frame_mean = clips.mean(1,keepdim=True)
        row_background = frame_mean.median(-1,keepdim=True).values
        coarse = F.adaptive_avg_pool2d(torch.maximum(frame_mean,row_background-.04),(8,8)).flatten(1)
        self.background.bias.copy_(coarse.quantile(.6,dim=0).clamp(.03,.97).logit())
        self.decode[-2].bias[0] = -1.5

    def forward(self,z):
        b = len(z)
        motion = self.motion(z).reshape(b,8,self.keys,64)
        motion = F.interpolate(self.temporal(motion),size=(self.frames,64),mode="bilinear",align_corners=True)
        h = self.stem(z).reshape(b,16,1,64) + motion
        sprite = self.decode(h.transpose(1,2).reshape(b*self.frames,16,8,8))
        cx,cy,vx,vy,width,height = self.trajectory(z).reshape(b,6,1,1,1).unbind(1)
        time = torch.linspace(-1,1,self.frames,device=z.device).reshape(1,-1,1,1)
        cx = .9*cx.tanh()+time*vx.tanh()
        cy = .35*cy.tanh()+.2*time*vy.tanh()
        xx = (self.axis.reshape(1,1,1,-1)-cx)/(.08+.45*width.sigmoid())
        yy = (self.axis.reshape(1,1,-1,1)-cy)/(.2+.55*height.sigmoid())
        # Premultiply opacity before resampling so boundaries blend continuously.
        intensity,alpha = sprite.split(1,dim=1)
        prior = self.mean_pose+(self.pose_coefficients(z) @ self.pose_basis).reshape(b,self.frames,16,16)
        prior = F.interpolate(prior.reshape(b*self.frames,1,16,16),size=sprite.shape[-2:],
                              mode="bilinear",align_corners=True).clamp(.015,.985)
        alpha = (prior.logit()+2*(alpha-.5)).sigmoid()*self.feather
        layer = place_sprite(torch.cat((alpha*intensity,alpha),1),
                             xx.reshape(b*self.frames,self.size),yy.reshape(b*self.frames,self.size))
        ink,opacity = layer.reshape(b,self.frames,2,self.size,self.size).unbind(2)
        background = F.interpolate((self.background(z)+self.illumination(z)).reshape(b,1,8,8),size=(self.size,self.size),
                                   mode="bilinear",align_corners=True).sigmoid()
        clip = ink+(1-opacity)*background
        pad = self.size//8
        return F.pad(clip[:,:,pad:-pad],(0,0,pad,pad))


def representation(x,variant):
    pixels = x.flatten(1)
    appearance = pixels / math.sqrt(pixels.shape[1])
    if variant=="pixels":
        return appearance
    if variant not in ("pixels-motion","foreground-motion"):
        raise ValueError("Unknown video transport representation")
    # Coarse first differences emphasize coherent local motion over codec noise.
    diff = F.avg_pool2d(x[:,1:]-x[:,:-1],2).flatten(1)
    features = [appearance,3*diff/math.sqrt(diff.shape[1])]
    if variant=="foreground-motion":
        # Local dark contrast inside the active picture emphasizes the small human figure.
        pad = x.shape[-1]//8
        crop = x[:,:,pad:-pad]
        local = F.avg_pool2d(F.pad(crop,(pad,pad,pad,pad),mode="replicate"),2*pad+1,stride=1)
        contrast = F.avg_pool2d((local-crop).relu(),2).flatten(1)
        features.append(4*contrast/math.sqrt(contrast.shape[1]))
    return torch.cat(features,dim=1)


def load_generator(path,device="cpu"):
    cp = torch.load(path,map_location="cpu",weights_only=True)
    c = cp["config"]
    if c["dataset"]!="kth6":
        raise ValueError("Expected a KTH six-action checkpoint")
    model = VideoGenerator(c["size"],c["frames"])
    model.load_state_dict(cp["weights"] if "weights" in cp else cp["task"]["model"])
    return model.to(device).eval()


@torch.inference_mode()
def generate(model,n,seed,chunk=8):
    if n<1 or chunk<1:
        raise ValueError("Sample and chunk sizes must be positive")
    z = torch.randn(n,model.latent,generator=torch.Generator().manual_seed(seed))
    device = next(model.parameters()).device
    return torch.cat([model(batch.to(device)).cpu() for batch in z.split(chunk)])
