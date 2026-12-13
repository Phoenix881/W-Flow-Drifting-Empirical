"""Unconditional generator, fixed transport geometry and independent digit reader."""
import torch
from torch import nn
from torch.nn import functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.network = nn.Sequential(
            nn.Linear(latent_dim, 32 * 7 * 7), nn.Unflatten(1, (32, 7, 7)),
            nn.GroupNorm(4, 32), nn.SiLU(), nn.Upsample(scale_factor=2),
            nn.Conv2d(32, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(24, 12, 3, padding=1),
            nn.GroupNorm(3, 12), nn.SiLU(), nn.Conv2d(12, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, noise):
        return self.network(noise)


def representation(images):
    """Injective linear features. Each resolution contributes mean squared pixel distance."""
    coarse = F.avg_pool2d(images, 2)
    return torch.cat((images.flatten(1) / 28, coarse.flatten(1) / 14), dim=1)


class DigitReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
                                      nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)

    def forward(self, images):
        return self.head(self.features(images))
