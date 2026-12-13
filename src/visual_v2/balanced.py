"""Bounded residual control for the revised KTH production protocol."""
import math

import torch

from src.transport import projection, residuals, sinkhorn_plan


@torch.no_grad()
def checked_plans(x, real, reference, scales, ratio, initial, policy):
    """Use the original Algorithm 2 plan at each tested L, including its final column scaling."""
    limit, tolerance = policy["max_iterations"], policy["marginal_l1"]
    if type(limit) is not int or not 1 <= initial <= limit or not 0 < tolerance < 1:
        raise ValueError("Invalid KTH Sinkhorn iteration cap or marginal tolerance")
    pairs = {(k, role): support[k] for k in x for role, support in (("cross", real), ("self", reference))}
    plans, stats = {}, {}
    pending = list(pairs)
    iterations = initial
    while pending:
        for k, role in pending:
            plans[k, role] = sinkhorn_plan(x[k], pairs[k, role], ratio * scales[k], iterations)
        # One device read for all ten marginals on the common path.
        errors = torch.stack([residuals(plans[key]) for key in pending]).tolist()
        retry = []
        for (k, role), error in zip(pending, errors):
            label = f"{k}/{role}"
            info = stats.setdefault(label, {"initial_l1": error})
            info.update(iterations=iterations, marginal_l1=error)
            if not all(math.isfinite(v) for v in error):
                raise FloatingPointError(f"Nonfinite {label} marginal L1 at L={iterations}: {error}")
            if max(error) > tolerance:
                if iterations == limit:
                    raise FloatingPointError(f"{label} marginal L1 {error} exceeds {tolerance} at cap "
                                             f"L={limit}; initial L={initial}: {info['initial_l1']}")
                retry.append((k, role))
        pending = retry
        iterations = min(limit, 2 * iterations)
    return plans, stats


def regression_terms(x, real, reference, plans, weights, scales):
    terms = {}
    for k, weight in weights.items():
        with torch.no_grad():
            attraction = projection(plans[k, "cross"], real[k])
            repulsion = projection(plans[k, "self"], reference[k])
            target = x[k] + (attraction - repulsion)
        terms[k] = weight * ((x[k] - target).square().sum(1).mean() / scales[k])
    return terms
