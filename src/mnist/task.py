"""Image adapter for the shared atomic training runner."""
import math
import os
import resource
import sys
from time import perf_counter

import torch

from experiments.evaluation import stream, sync
from src.mnist.data import CACHE, load_parts
from src.mnist.evaluation import evaluate
from src.mnist.models import DigitReader, Generator, representation
from src.objectives import drifting_loss, wflow_loss
from src.transport import residuals, sinkhorn_plan


def check_device(device):
    if device not in ("mps","cpu"):
        raise ValueError("Select mps or cpu")
    if device == "mps" and (not torch.backends.mps.is_available() or
                            os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None,"0")):
        raise RuntimeError("Native MPS unavailable or operator fallback enabled. Use a GPU-enabled terminal "
                           "with fallback disabled, or select --device cpu for the entire queue.")


class MnistTask:
    def __init__(self, config, root=CACHE):
        self.started = perf_counter()
        self.prior_seconds = 0.
        self.c = c = config
        self.device = c["device"]
        check_device(self.device)
        torch.set_num_threads(c["threads"])
        self.parts = load_parts(root, ("train","validation"))
        self.reader = DigitReader().eval().requires_grad_(False)
        self.reader.load_state_dict(torch.load(root/"reader.pt",weights_only=True))
        torch.manual_seed(c["rng_seeds"]["init"])
        self.model = Generator(c["latent_dim"]).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"], betas=tuple(c["betas"]))
        self.prior = torch.tensor(c["prior"],dtype=torch.float64)
        self.streams = {k:stream(c,k) for k in ("query","reference","data")}

    def generated(self, rng):
        z = torch.randn(self.c["batch"],self.model.latent_dim,generator=rng)
        return representation(self.model(z.to(self.device)))

    def train(self, step):
        real, labels = self.parts["train"].draw(self.c["batch"],self.prior,self.streams["data"])
        h = self.generated(self.streams["query"])
        r = representation(real.to(self.device))
        self.opt.zero_grad(set_to_none=True)
        if self.c["method"] == "wflow":
            with torch.no_grad():
                ref = self.generated(self.streams["reference"])
            loss = wflow_loss(h,r,ref,**self.c["objective"])
        else:
            loss = drifting_loss(h,r,**self.c["objective"])
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite objective at update {step}")
        loss.backward()
        self.opt.step()
        sync(self.device)
        return dict(loss=value, active_wall_seconds=self.active_seconds(), real_counts=labels.bincount(minlength=10).tolist())

    @torch.inference_mode()
    def diagnose(self):
        if self.c["method"] != "wflow":
            return {}
        h = self.generated(stream(self.c,"diagnostic_query"))
        real, _ = self.parts["train"].draw(len(h),self.prior,stream(self.c,"diagnostic_data"))
        obj = self.c["objective"]
        plans = {}
        for k,support in (("cross",representation(real.to(self.device))),
                          ("self",self.generated(stream(self.c,"diagnostic_reference")))):
            plan = sinkhorn_plan(h,support,obj["epsilon"],obj["iterations"])
            row, col = residuals(plan).tolist()
            plans[k] = dict(row_l1=row,col_l1=col)
        return dict(kind="transport_probe",plans=plans)

    def evaluate(self, n):
        return evaluate(self.model,self.reader,self.parts["validation"],self.c,n,"validation")

    def resources(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row = dict(process_high_water_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                   parameters=sum(p.numel() for p in self.model.parameters()))
        if self.device=="mps":
            row.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                       mps_driver_bytes=torch.mps.driver_allocated_memory())
        return row

    def active_seconds(self):
        return self.prior_seconds + perf_counter() - self.started

    def state(self):
        return dict(model=self.model.state_dict(),optimizer=self.opt.state_dict(), active_seconds=self.active_seconds(),
                    streams={k:r.get_state() for k,r in self.streams.items()})

    def restore(self, state):
        self.prior_seconds = state["active_seconds"]
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        for k,r in self.streams.items():
            r.set_state(state["streams"][k])
