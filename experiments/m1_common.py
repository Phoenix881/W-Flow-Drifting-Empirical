"""Shared settings and provenance for bounded M1 pilots and benchmarks."""

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.generator import Generator, training_step

ROOT = Path(__file__).resolve().parents[1]
SEEDS = dict(init=1701, data=1702, query=1703, reference=1704,
             evaluation_data=1705, evaluation_latent=1706, control=1707)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def provenance(script, device):
    paths = [*sorted((ROOT / "src").glob("*.py")), Path(__file__), Path(script), ROOT / "requirements.txt"]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), source_sha256=hashes,
                git_base=revision.stdout.strip() or None, macos=platform.mac_ver()[0],
                machine=platform.machine(), python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), device=device, dtype="float32", seeds=SEEDS)


def rng(name):
    return torch.Generator(device="cpu").manual_seed(SEEDS[name])


def setup(device):
    torch.set_num_threads(1)
    if device == "mps" and (not torch.backends.mps.is_available()
                            or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0")):
        raise RuntimeError("This benchmark requires accessible MPS with CPU fallback disabled")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


class Trial:
    """One independent pilot. Paired methods share initial weights, real data and query noise."""
    def __init__(self, target, method, device, batch, width, epsilon, iterations, lr):
        torch.manual_seed(SEEDS["init"])
        self.model = Generator(target.centers.shape[1], width=width).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.target, self.method, self.device = target, method, device
        self.batch, self.epsilon, self.iterations = batch, epsilon, iterations
        self.data, self.query, self.reference = rng("data"), rng("query"), rng("reference")
        self.counts = torch.zeros(len(target.centers), dtype=torch.long)

    def step(self):
        real, labels = self.target.sample(self.batch, self.data)
        self.counts += labels.bincount(minlength=len(self.counts))
        return training_step(self.model, self.optimizer, self.method, real.to(self.device),
                             self.query, self.reference, epsilon=self.epsilon, iterations=self.iterations)
