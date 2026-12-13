"""Matched repair for the periodic artifact in the first V2 subpixel output head."""
import torch
from torch import nn
from src.visual_v2.models import VideoGenerator as SubpixelGenerator


class VideoGenerator(SubpixelGenerator):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.GroupNorm(4,16),nn.SiLU(),
                                  nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),
                                  nn.Conv2d(16,1,3,padding=1),nn.Sigmoid())


def load_generator(path,device="cpu",ema=True):
    cp = torch.load(path,weights_only=True,map_location="cpu")
    if cp["format"]!="m5-v2-resize":
        raise ValueError("Expected an M5 V2 resize-convolution checkpoint")
    model = VideoGenerator()
    model.load_state_dict(cp["ema" if ema else "ordinary"])
    return model.to(device).eval()
