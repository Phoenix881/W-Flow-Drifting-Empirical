"""Unconditional synthetic generator and the shared training-step entry point."""

import torch
from torch import nn

from .objectives import drifting_loss, wflow_loss


class Generator(nn.Sequential):
    def __init__(self, dimension: int, latent_dim: int = 128, width: int = 128, depth: int = 3):
        if min(dimension, latent_dim, width, depth) < 1:
            raise ValueError("All MLP dimensions and depth must be positive")
        layers = []
        inputs = latent_dim
        for _ in range(depth):
            layers.extend((nn.Linear(inputs, width), nn.SiLU()))
            inputs = width
        super().__init__(*layers, nn.Linear(width, dimension))
        self.latent_dim = latent_dim


def training_step(model, optimizer, method, real, query_rng, reference_rng, *,
                  epsilon=1.0, iterations=40, eta=1.0, temperatures=(0.02, 0.05, 0.2)):
    """CPU latent streams give paired draws across devices. Each reference uses fresh noise."""
    shape = (len(real), model.latent_dim)
    optimizer.zero_grad(set_to_none=True)
    x = model(torch.randn(shape, generator=query_rng).to(real.device))
    if method == "wflow":
        with torch.no_grad():
            reference = model(torch.randn(shape, generator=reference_rng).to(real.device))
        loss = wflow_loss(x, real, reference, epsilon, iterations, eta)
    elif method == "drifting":
        loss = drifting_loss(x, real, temperatures)
    else:
        raise ValueError(f"Unknown method {method!r}")
    loss.backward()
    optimizer.step()
    return loss.detach()
