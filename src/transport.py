"""Balanced, uniform-mass transport for W-Flow Algorithm 2 (Han et al., v2)."""

import math

import torch
from torch import Tensor


def validate_particles(x: Tensor, y: Tensor) -> None:
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(*x.shape, *y.shape) < 1:
        raise ValueError("Expected nonempty [particles, coordinates] matrices of equal width")
    if x.dtype not in (torch.float32, torch.float64) or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("Use matching devices and float32 or float64 dtypes")


@torch.no_grad()
def sinkhorn_plan(x: Tensor, y: Tensor, epsilon: float, iterations: int) -> Tensor:
    """Return the N x M coupling after exactly L row/column scalings, v0=1."""
    validate_particles(x, y)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    distances = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
    log_kernel = distances.square().mul_(-0.5 / epsilon)
    log_a, log_b = -math.log(len(x)), -math.log(len(y))
    log_v = y.new_zeros(len(y))
    for _ in range(iterations):
        log_u = log_a - torch.logsumexp(log_kernel + log_v, dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    return (log_kernel + log_u[:, None] + log_v).exp()


def projection(plan: Tensor, support: Tensor) -> Tensor:
    """Eq. 12 divides by the prescribed uniform mass even at finite L."""
    return (plan @ support) * plan.shape[0]


def residuals(plan: Tensor) -> Tensor:
    """L1 errors of the row and column marginals, in probability mass."""
    return torch.stack(((plan.sum(1) - 1 / plan.shape[0]).abs().sum(),
                        (plan.sum(0) - 1 / plan.shape[1]).abs().sum()))
