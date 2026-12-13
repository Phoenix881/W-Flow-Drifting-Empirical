"""Analytic targets in project spec §4.1. Draw on CPU for matched backend inputs."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Mixture:
    centers: Tensor
    probabilities: Tensor
    sigma: float

    def __post_init__(self):
        if (self.centers.ndim != 2 or min(self.centers.shape) < 1
                or self.probabilities.shape != (len(self.centers),)
                or self.centers.device.type != "cpu" or self.probabilities.device.type != "cpu"
                or self.centers.dtype != torch.float32 or self.probabilities.dtype != torch.float32):
            raise ValueError("Supply CPU float32 centers [K,d] and probabilities [K]")
        if (not torch.isfinite(self.centers).all() or not (self.probabilities >= 0).all()
                or not torch.isclose(self.probabilities.sum(), torch.tensor(1.0))
                or not math.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("Invalid centers, probabilities or standard deviation")

    def sample(self, count: int, rng: torch.Generator) -> tuple[Tensor, Tensor]:
        if count < 1:
            raise ValueError("count must be positive")
        labels = torch.multinomial(self.probabilities, count, replacement=True, generator=rng)
        noise = torch.randn(count, self.centers.shape[1], generator=rng)
        return self.centers[labels] + self.sigma * noise, labels


def ring(dimension: int, minority_mass: float) -> Mixture:
    if dimension < 2 or not 0 <= minority_mass <= 1:
        raise ValueError("The ring needs dimension >= 2 and minority mass in [0,1]")
    angles = torch.arange(8) * (math.pi / 4)
    centers = torch.zeros(8, dimension)
    centers[:, :2] = 4 * torch.stack((angles.cos(), angles.sin()), dim=1)
    probabilities = [(1 - minority_mass) / 6] * 6 + [minority_mass / 2] * 2
    return Mixture(centers, torch.tensor(probabilities), 0.35)
