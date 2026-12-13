"""One-pass residual video generator and supervised clip feature extractor."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class VideoBlock(nn.Module):
    def __init__(self, incoming, width, double_time):
        super().__init__()
        self.double_time = double_time
        self.skip = nn.Conv2d(incoming, width, 1)
        self.spatial = nn.Sequential(nn.Conv2d(incoming, width, 3, padding=1),
                                     nn.GroupNorm(4, width), nn.SiLU())
        self.temporal = nn.Conv2d(width, width, (3, 1), padding=(1, 0))
        self.finish = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        if self.double_time:
            x = x.repeat_interleave(2, dim=1)
        b, t = x.shape[:2]
        up = F.interpolate(x.flatten(0, 1), scale_factor=2, mode="nearest")
        h = self.spatial(up)
        _, c, side, _ = h.shape
        time_grid = h.reshape(b, t, c, side*side).transpose(1, 2)
        mixed = self.temporal(time_grid).transpose(1, 2).reshape_as(h)
        return ((self.skip(up) + self.finish(mixed)) / math.sqrt(2)).reshape(b, t, c, side, side)


class VideoGenerator(nn.Module):
    latent = 128
    frames = 16
    size = 64

    def __init__(self):
        super().__init__()
        self.seed = nn.Linear(self.latent, 4*128*4*4)
        self.blocks = nn.Sequential(VideoBlock(128, 64, True), VideoBlock(64, 32, True),
                                    VideoBlock(32, 16, False))
        self.head = nn.Sequential(nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 4, 3, padding=1),
                                  nn.PixelShuffle(2), nn.Sigmoid())

    def forward(self, z):
        grid = self.seed(z).reshape(len(z), 4, 128, 4, 4)
        frames = self.head(self.blocks(grid).flatten(0, 1)).reshape(len(z), 16, 64, 64)
        return F.pad(frames[:, :, 8:-8], (0, 0, 8, 8))


def conv(incoming, width):
    return nn.Sequential(nn.Conv2d(incoming, width, 3, stride=2, padding=1),
                         nn.GroupNorm(4, width), nn.SiLU(),
                         nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(4, width), nn.SiLU())


class ActionNet(nn.Module):
    """Shared local temporal windows, followed by order-sensitive temporal aggregation."""
    def __init__(self, width=16):
        super().__init__()
        self.fine = conv(4, width)
        self.shape = conv(width, 2*width)
        self.motion = conv(2*width, 3*width)
        self.aggregate = nn.Sequential(nn.Linear(4*4*3*width, 96), nn.LayerNorm(96), nn.SiLU())
        self.head = nn.Linear(96, 6)

    def maps(self, clips):
        x = clips[:, :, 8:-8]
        # Whole-clip centering/contrast avoids a subject-brightness label shortcut.
        x = (x - x.mean((1, 2, 3), keepdim=True)) / x.std((1, 2, 3), keepdim=True).clamp_min(.04)
        a, b = x[:, 0::2], x[:, 1::2]
        prior = torch.cat((a[:, :1], a[:, :-1]), 1)
        planes = torch.stack((a, b-a, a-prior, (a-prior).abs()), 2).flatten(0, 1)
        fine = self.fine(planes)
        shape = self.shape(fine)
        motion = self.motion(shape)
        pooled = F.adaptive_avg_pool2d(motion, (2, 2)).reshape(len(x), 4, 2, -1).mean(2)
        embedding = self.aggregate(pooled.flatten(1))
        return fine, shape, motion, embedding

    def forward(self, x):
        return self.head(self.maps(x)[-1])


def groups(encoder, clips):
    fine, shape, motion, global_clip = encoder.maps(clips)
    def pool(x, bins, side):
        # CPU and Metal support divisible pooling kernels, including a rectangular active image.
        spatial = F.adaptive_avg_pool2d(x, side)
        return spatial.reshape(len(clips), bins, 8//bins, -1).mean(2).flatten(1)
    delta = motion.reshape(len(clips), 8, *motion.shape[1:]).diff(dim=1)
    change = F.adaptive_avg_pool2d(delta.abs().flatten(0, 1), (2, 2)).reshape(len(clips), 7, -1)
    pixel = F.avg_pool2d(clips[:, ::2], 4)
    edges = pixel[:, :, :, 1:] - pixel[:, :, :, :-1]
    return {"appearance": torch.cat((pixel.flatten(1), edges.flatten(1)), 1),
            "fine": pool(fine, 2, (6, 8)), "shape": pool(shape, 4, (3, 4)),
            "motion": change.flatten(1), "global": global_clip}


def load_generator(path, device="cpu", ema=True):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["format"] != "m5-v2-residual":
        raise ValueError("Expected a portable M5 V2 generator")
    model = VideoGenerator()
    model.load_state_dict(payload["ema" if ema else "ordinary"])
    return model.to(device).eval()
