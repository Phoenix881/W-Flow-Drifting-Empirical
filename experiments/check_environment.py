"""Verify a few FP32 operations and gradients on the requested backend."""

import argparse
import math
import os
import platform

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    device = torch.device(parser.parse_args().device)

    print(f"macOS={platform.mac_ver()[0] or 'n/a'} architecture={platform.machine()}")
    print(f"Python={platform.python_version()} PyTorch={torch.__version__} NumPy={np.__version__}")
    print(f"mps_built={torch.backends.mps.is_built()} mps_available={torch.backends.mps.is_available()}")
    if device.type == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0"):
            parser.exit(1, "Unset PYTORCH_ENABLE_MPS_FALLBACK for an explicit MPS check.\n")
        if not torch.backends.mps.is_available():
            parser.exit(1, "MPS is unavailable to this process.\n")

    coordinates = torch.from_numpy(np.array([[0, 0], [3, 4]], dtype=np.float32)).to(device)
    comparison = torch.tensor([[0, 0], [0, 4], [3, 0]], dtype=torch.float32, device=device)
    distances = torch.cdist(coordinates, comparison)
    reduced = torch.logsumexp(-distances, dim=1)
    weights = torch.tensor([2, -1], dtype=torch.float32, device=device, requires_grad=True)
    loss = (coordinates[1] @ weights - 5).square()
    (gradient,) = torch.autograd.grad(loss, weights)

    if device.type == "mps":
        torch.mps.synchronize()
    expected_distances = torch.tensor([[0.0, 4.0, 3.0], [5.0, 3.0, 4.0]])
    expected_reduction = torch.tensor([
        math.log(sum(math.exp(-distance) for distance in row))
        for row in expected_distances.tolist()
    ])
    torch.testing.assert_close(distances.cpu(), expected_distances)
    torch.testing.assert_close(reduced.cpu(), expected_reduction)
    torch.testing.assert_close(gradient.cpu(), torch.tensor([-18.0, -24.0]))
    print(f"{device.type}: passed FP32 cdist, logsumexp, and autograd checks")


if __name__ == "__main__":
    main()
