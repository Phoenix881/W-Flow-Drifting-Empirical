"""Synthetic task adapter. Training delegates to the tested M1 entry point."""
import math
import os
import resource
import sys

import torch

from experiments.evaluation import evaluate, stream, sync
from src.generator import Generator, training_step
from src.synthetic import ring
from src.transport import residuals, sinkhorn_plan


class SyntheticTask:
    def __init__(self, config):
        self.c = c = config
        self.device = c["device"]
        if self.device == "mps" and (not torch.backends.mps.is_available() or
                                     os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0")):
            raise RuntimeError("MPS requested: use a GPU-capable process with operator fallback disabled")
        torch.set_num_threads(c["threads"])
        torch.manual_seed(c["rng_seeds"]["init"])
        self.model = Generator(c["dimension"], c["latent_dim"], c["width"], c["depth"]).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=c["lr"], betas=tuple(c["protocol"]["betas"]),
                                          eps=c["protocol"]["adam_epsilon"], weight_decay=c["protocol"]["weight_decay"])
        self.target = ring(c["dimension"], c["minority_mass"])
        self.streams = {s:stream(c,s) for s in ("data","query","reference")}
        self.missing = [0, 0, 0, 0]  # mode 6, mode 7, both absent, at least one absent

    def train(self, step):
        self.model.train()
        c = self.c
        real, labels = self.target.sample(c["batch"], self.streams["data"])
        loss = training_step(self.model, self.optimizer, c["method"], real.to(self.device),
                             self.streams["query"], self.streams["reference"], **c["objective"]).item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {c['method']} loss at update {step}")
        counts = labels.bincount(minlength=8).tolist()
        a, b = counts[6] == 0, counts[7] == 0
        self.missing = [x+int(y) for x,y in zip(self.missing, (a,b,a and b,a or b))]
        sync(self.device)
        return dict(objective=c["method"], loss=loss, real_counts=counts,
                    missing_batch_fractions=[v/step for v in self.missing])

    @torch.inference_mode()
    def diagnose(self):
        c = self.c
        if c["method"] != "wflow":
            return {}
        def generate(name):
            z = torch.randn(c["batch"], c["latent_dim"], generator=stream(c,name))
            return self.model(z.to(self.device))
        query = generate("diagnostic_query")
        real, _ = self.target.sample(c["batch"], stream(c,"diagnostic_data"))
        results = {}
        for name, support in (("cross",real.to(self.device)), ("self",generate("diagnostic_reference"))):
            cost = .5 * torch.cdist(query, support, compute_mode="donot_use_mm_for_euclid_dist").square()
            plan = sinkhorn_plan(query, support, c["objective"]["epsilon"], c["objective"]["iterations"])
            row,col = residuals(plan).tolist()
            if not all(math.isfinite(v) for v in (row,col)):
                raise FloatingPointError("Nonfinite Sinkhorn diagnostic")
            results[name] = dict(row_l1=row, col_l1=col, mean_cost=cost.mean().item(), max_cost=cost.max().item(),
                                 mean_cost_over_epsilon=cost.mean().item()/c["objective"]["epsilon"])
        warnings = [f"{name} row L1 exceeds 0.02" for name,plan in results.items() if plan["row_l1"] > .02]
        return dict(kind="transport_probe", plans=results, warnings=warnings)

    def evaluate(self, n):
        return evaluate(self.model, self.target, self.c, n)

    def resources(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info = dict(process_high_water_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                    parameters=sum(p.numel() for p in self.model.parameters()))
        if self.device == "mps":
            info.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                        mps_driver_bytes=torch.mps.driver_allocated_memory())
        return info

    def state(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), scheduler=None,
                    objective=None, cpu_rng=torch.get_rng_state(),
                    mps_rng=torch.mps.get_rng_state() if self.device=="mps" else None,
                    streams={k:r.get_state() for k,r in self.streams.items()}, missing=self.missing)

    def restore(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if self.device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        for k,r in self.streams.items():
            r.set_state(state["streams"][k])
        self.missing = state["missing"]
