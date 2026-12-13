"""Synthetic objectives on vector particles (identity representation)."""

import math

import torch
from torch import Tensor

from .transport import projection, sinkhorn_plan, validate_particles


@torch.no_grad()
def wflow_target(x: Tensor, real: Tensor, reference: Tensor, epsilon: float,
                 iterations: int, eta: float = 1.0) -> Tensor:
    """Han et al., Algorithms 1–2. The caller supplies an independent reference."""
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    attractive = projection(sinkhorn_plan(x, real, epsilon, iterations), real)
    self_map = projection(sinkhorn_plan(x, reference, epsilon, iterations), reference)
    return x + eta * (attractive - self_map)


def wflow_loss(x: Tensor, real: Tensor, reference: Tensor, epsilon: float,
               iterations: int, eta: float = 1.0) -> Tensor:
    target = wflow_target(x, real, reference, epsilon, iterations, eta)
    return (x - target).square().sum(dim=1).mean()


def _distances(x: Tensor, real: Tensor) -> Tensor:
    validate_particles(x, real)
    if len(x) < 2:
        raise ValueError("Drifting requires at least two generated particles for self exclusion")
    return torch.cdist(x, torch.cat((real, x)), compute_mode="donot_use_mm_for_euclid_dist")


def _mask_self(distances: Tensor, positives: int) -> Tensor:
    distances[:, positives:].fill_diagonal_(float("inf"))
    return distances


def _field(x: Tensor, real: Tensor, distances: Tensor, temperature: float) -> Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    logits = -distances / temperature
    affinity = ((logits.log_softmax(1) + logits.log_softmax(0)) * 0.5).exp()
    pos, neg = affinity.split((len(real), len(x)), dim=1)
    return (pos @ real) * neg.sum(1, keepdim=True) - (neg @ x) * pos.sum(1, keepdim=True)


@torch.no_grad()
def drifting_field(x: Tensor, real: Tensor, temperature: float) -> Tensor:
    """Deng et al., Algorithm 2 alone, with hard self-exclusion."""
    return _field(x, real, _mask_self(_distances(x, real), len(real)), temperature)


def drifting_loss(x: Tensor, real: Tensor, temperatures: tuple[float, ...] = (0.02, 0.05, 0.2)) -> Tensor:
    """Appendix A.6 scales before masking, RMS-normalizes each field, and uses MSE."""
    if not temperatures:
        raise ValueError("Specify at least one Drifting temperature")
    with torch.no_grad():
        distances = _distances(x, real)
        scale = distances.mean()
        input_scale = (scale / math.sqrt(x.shape[1])).clamp_min(1e-3)
        scaled_x, scaled_real = x / input_scale, real / input_scale
        normalized = _mask_self(distances / scale.clamp_min(1e-3), len(real))
        target = scaled_x.clone()
        for temperature in temperatures:
            field = _field(scaled_x, scaled_real, normalized, temperature)
            target.add_(field / field.square().mean().clamp_min(1e-8).sqrt())
    return (x / input_scale - target).square().mean()
