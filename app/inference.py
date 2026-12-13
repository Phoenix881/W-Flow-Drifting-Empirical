"""Bounded CPU generation using the trained architectures and their approved loaders."""
from functools import lru_cache
import hashlib
from time import perf_counter

import torch

from app.catalog import Model
from experiments.mnist_v2 import load_generator as load_mnist_v2
from src.generator import Generator
from src.mnist.inference import load_generator as load_mnist_m4
from src.visual_v2.resize import load_generator as load_kth_v2

LIMITS = {"synthetic": 4096, "image": 64, "video": 8}


def validate_request(request, catalog):
    if not isinstance(request, dict) or set(request) != {"ids", "seed", "count", "weights", "device"}:
        raise ValueError("Use the laboratory generation form.")
    ids, seed, count, weights, device = (request[k] for k in ("ids", "seed", "count", "weights", "device"))
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 2
            or any(not isinstance(k, str) or k not in catalog for k in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Select one or two available checkpoints.")
    models = [catalog[k] for k in ids]
    if len(models) == 2 and (models[0].match != models[1].match
                             or models[0].config["method"] == models[1].config["method"]
                             or models[0].public()["latent_dim"] != models[1].public()["latent_dim"]):
        raise ValueError("Select a matched pair with compatible latent draws.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer from 0 to 4,294,967,295.")
    limit = LIMITS[models[0].lab]
    if type(count) is not int or not 1 <= count <= limit:
        raise ValueError(f"Sample count must be an integer from 1 to {limit}.")
    if device != "cpu":
        raise ValueError("Phase 1 inference uses CPU. Select CPU in the lab.")
    if any(weights not in model.weights for model in models):
        raise ValueError("Those weights are unavailable for this checkpoint.")
    return models, seed, count, weights


class Inference:
    def __init__(self, catalog):
        self.catalog = catalog
        self.load = lru_cache(maxsize=6)(self._load)

    @torch.inference_mode()
    def _load(self, model_id, weights):
        entry: Model = self.catalog[model_id]
        handle = entry.checkpoint.checkpoint()
        if entry.lab == "synthetic":
            c = entry.config
            cp = torch.load(handle, map_location="cpu", weights_only=True)
            if cp["run_id"] != entry.manifest["run_id"] or cp["step"] != entry.step or cp["config"] != c:
                raise ValueError("Synthetic checkpoint differs from its frozen run.")
            model = Generator(c["dimension"], c["latent_dim"], c["width"], c["depth"])
            model.load_state_dict(cp["task"]["model"])
        elif entry.variant == "m4":
            model = load_mnist_m4(handle)
        elif entry.lab == "image":
            model = load_mnist_v2(handle, ema=weights == "ema")
        else:
            model = load_kth_v2(handle, ema=weights == "ema")
        model.eval()
        latent_dim = entry.public()["latent_dim"]
        model(torch.zeros(1, latent_dim))  # warm up before timing a forward call
        return model

    @torch.inference_mode()
    def generate(self, entry, seed, count, weights):
        start = perf_counter()
        model = self.load(entry.id, weights)
        prepare_ms = 1000 * (perf_counter() - start)
        rng = torch.Generator().manual_seed(seed)
        latents = torch.randn(count, entry.public()["latent_dim"], generator=rng)
        start = perf_counter()
        output = model(latents)
        forward_ms = 1000 * (perf_counter() - start)
        if tuple(output.shape) != (count, *entry.output_shape) or not torch.isfinite(output).all():
            raise ValueError("Checkpoint returned an invalid shape or nonfinite samples.")
        if entry.lab != "synthetic" and (float(output.min()) < 0 or float(output.max()) > 1):
            raise ValueError("Visual output fell outside the documented range.")
        return output, dict(forward_ms=forward_ms, prepare_ms=prepare_ms,
                            parameters=sum(p.numel() for p in model.parameters()),
                            sample_sha256=hashlib.sha256(output.numpy().tobytes()).hexdigest())
