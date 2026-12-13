"""Portable inference for local training checkpoints and exported generator weights."""
from time import perf_counter

import torch

from experiments.evaluation import sync
from src.mnist.models import Generator


def load_generator(path, device="cpu"):
    cp = torch.load(path, weights_only=True, map_location="cpu")
    if cp.get("format") == "mnist-generator-v1":
        weights = cp["weights"]
    elif cp.get("version") == 1 and cp.get("config", {}).get("dataset") == "mnist":
        weights = cp["task"]["model"]
    else:
        raise ValueError("Expected an M4 MNIST generator checkpoint")
    model = Generator(cp["config"]["latent_dim"])
    model.load_state_dict(weights)
    return model.eval().to(device)


@torch.inference_mode()
def generate(model, count, seed, chunk=64):
    """Return CPU FP32 [N,1,28,28] in [0,1], with no data or classifier dependency."""
    if count < 1 or chunk < 1:
        raise ValueError("count and chunk must be positive")
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    images = []
    for start in range(0, count, chunk):
        z = torch.randn(min(chunk, count-start), model.latent_dim, generator=rng)
        images.append(model(z.to(device)).cpu())
    return torch.cat(images)


@torch.inference_mode()
def timing(model, device):
    rows = []
    for batch in (1, 32):
        z = torch.zeros(batch, model.latent_dim, device=device)
        for _ in range(3):
            model(z)
        times = []
        for _ in range(15):
            sync(device)
            start = perf_counter()
            model(z)
            sync(device)
            times.append(perf_counter()-start)
        median = sorted(times)[7]
        rows.append(dict(batch=batch, median_seconds=median, range_seconds=[min(times), max(times)],
                         samples_per_second=batch/median, repeats=len(times)))
    return rows
