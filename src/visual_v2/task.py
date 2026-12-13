"""Independent couplings per feature group. All cross-method losses reuse the verified estimators."""
import copy
import math
from time import perf_counter

import torch
from experiments.evaluation import stream, sync
from experiments.registry import save
from src.kth.evaluation import gif, rng
from src.kth.model import generate, representation
from src.mnist.task import MnistTask
from src.objectives import drifting_loss, wflow_loss
from src.transport import residuals, sinkhorn_plan
from src.visual_v2.balanced import checked_plans, regression_terms
from src.visual_v2.models import groups
from src.visual_v2.resize import VideoGenerator


class Geometry:
    """Cache deterministic train features only. Global clip indices map to compact training rows."""
    def __init__(self, data, encoder, variant, weights, device):
        self.data, self.encoder, self.variant = data, encoder, variant
        self.weights = weights if variant == "groups" else {"handcrafted": 1.}
        self.scales = {}
        ids = torch.cat(data.groups["train"])
        self.lookup = torch.full((len(data.meta),), -1, dtype=torch.long)
        self.lookup[ids] = torch.arange(len(ids))
        self.bank = {}
        if variant == "groups":
            with torch.no_grad():
                chunks = []
                for batch in ids.split(16):
                    chunks.append({k:v.cpu() for k,v in self.raw(data.pixels(batch).to(device)).items()})
                self.bank = {k:torch.cat([chunk[k] for chunk in chunks]) for k in self.weights}
        random = rng(923)
        costs = {k:[] for k in self.weights}
        for _ in range(16):
            pair, _ = data.draw("train", 32, random)
            feat = self.real(pair, device)
            for k, value in feat.items():
                a,b = value.chunk(2)
                costs[k].append(.5*(a-b).square().sum(1))
        for k in self.weights:
            median = torch.cat(costs[k]).median().item()
            if not math.isfinite(median) or median <= 1e-9:
                raise ValueError("Collapsed training feature group "+k)
            self.scales[k] = median

    def raw(self, x):
        if self.variant == "handcrafted":
            return {"handcrafted": representation(x, "foreground-motion")}
        return {k:v/math.sqrt(v.shape[1]) for k,v in groups(self.encoder,x).items()}

    def real(self, ids, device):
        rows = self.lookup[ids]
        if (rows < 0).any():
            raise ValueError("Training transport attempted to read a non-training ID")
        if self.bank:
            return {k:features[rows].to(device) for k,features in self.bank.items()}
        return self.raw(self.data.pixels(ids).to(device))

    def terms(self, method, x, real, ref, ratio, iterations):
        result = {}
        for k, weight in self.weights.items():
            if method == "wflow":
                loss = wflow_loss(x[k], real[k], ref[k], ratio*self.scales[k], iterations)
                # Train-median squared-distance normalization of group loss; preserve V1 units for control.
                if self.variant == "groups":
                    loss = loss/self.scales[k]
            else:
                loss = drifting_loss(x[k], real[k])
            result[k] = weight*loss
        return result


class GeneratorTask(MnistTask):
    def __init__(self, c, data, geometry, evaluate, path, parent=None):
        self.c, self.device, self.data = c,c["device"],data
        self.geometry, self.score, self.path = geometry,evaluate,path
        torch.manual_seed(c["rng_seeds"]["init"])
        self.model = VideoGenerator().to(self.device)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"])
        self.streams = {k:stream(c,k) for k in ("query","reference","data")}
        self.started, self.prior_seconds, self.step = perf_counter(), 0., 0
        if parent:
            self.restore(parent["task"])
            self.prior_seconds = 0.

    def state(self):
        return dict(**super().state(), ema=self.ema.state_dict())

    def restore(self, state):
        super().restore(state)
        self.ema.load_state_dict(state["ema"])

    def draw(self, stream_rng):
        z = torch.randn(self.c["batch"], self.model.latent, generator=stream_rng)
        return self.model(z.to(self.device))

    def train(self, step):
        self.step = step
        c = self.c
        global_step = c["offset"]+step
        start = perf_counter()
        self.opt.param_groups[0]["lr"] = c["lr"]*min(1., global_step/max(c["warmup"], 1))
        ids, labels = self.data.draw("train", c["batch"], self.streams["data"])
        real = self.geometry.real(ids,self.device)
        clips = self.draw(self.streams["query"])
        x = self.geometry.raw(clips)
        ref = None
        if c["method"] == "wflow":
            with torch.no_grad():
                ref = self.geometry.raw(self.draw(self.streams["reference"]))
        detail = {}
        if c.get("sinkhorn_policy") and c["method"] == "wflow":
            plans, stats = checked_plans(x, real, ref, self.geometry.scales, c["epsilon_ratio"],
                                         c["iterations"], c["sinkhorn_policy"])
            terms = regression_terms(x, real, ref, plans, self.geometry.weights, self.geometry.scales)
            detail["max_marginal_l1"] = max(max(s["marginal_l1"]) for s in stats.values())
            detail["sinkhorn_retries"] = {k:s for k,s in stats.items() if s["iterations"] > c["iterations"]}
        else:
            terms = self.geometry.terms(c["method"],x,real,ref,c["epsilon_ratio"],c["iterations"])
        loss = sum(terms.values())
        probe = step == 1 or step % c["diagnose_every"] == 0
        if probe:
            before = [p.detach().clone() for p in self.model.parameters()]
            detail["group_clip_gradient_l2"] = {k:float(torch.autograd.grad(v, clips, retain_graph=True)[0].norm())
                                                for k,v in terms.items()}
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if probe:
            detail["branch_gradient_l2"] = {k:float(torch.stack([p.grad.norm().square() for p in m.parameters()]).sum().sqrt())
                                           for k,m in self.model.named_children()}
        self.opt.step()
        with torch.no_grad():
            decay = min(c["ema_decay"], 1-1/global_step)
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.model.parameters()), 1-decay)
            if probe:
                detail["parameter_update_l2"] = float(torch.stack([(a-b).square().sum() for a,b in
                                                                  zip(before,self.model.parameters())]).sum().sqrt())
                active = clips[:,:,8:-8]
                detail["saturation_fraction"] = float(((active<.01)|(active>.99)).float().mean())
                detail["group_losses"] = {k:float(v.detach()) for k,v in terms.items()}
        sync(self.device)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite V2 loss")
        return dict(loss=value, update_seconds=perf_counter()-start, global_step=global_step,
                    active_wall_seconds=self.active_seconds(), real_clip_indices=ids.tolist(),
                    real_counts=labels.bincount(minlength=6).tolist(), **detail)

    @torch.no_grad()
    def diagnose(self):
        c, geom = self.c, self.geometry
        x = geom.raw(self.draw(stream(c,"diagnostic_query")))
        ref = geom.raw(self.draw(stream(c,"diagnostic_reference")))
        ids, labels = self.data.draw("train", c["batch"], stream(c,"diagnostic_data"))
        real = geom.real(ids, self.device)
        metrics = {}
        if c.get("sinkhorn_policy"):
            plans, stats = checked_plans(x, real, ref, geom.scales, c["epsilon_ratio"],
                                         c["iterations"], c["sinkhorn_policy"])
        for k in geom.weights:
            # A fixed W cross-plan diagnostic evaluates matching geometry for either training method.
            eps = geom.scales[k]*c["epsilon_ratio"]
            if c.get("sinkhorn_policy"):
                cross, self_plan = plans[k, "cross"], plans[k, "self"]
            else:
                cross = sinkhorn_plan(x[k],real[k],eps,c["iterations"])
                self_plan = sinkhorn_plan(x[k],ref[k],eps,c["iterations"])
            marg = torch.cat((residuals(cross),residuals(self_plan)))
            if not torch.isfinite(marg).all() or (c["method"]=="wflow" and marg.max()>.02):
                raise FloatingPointError(f"Marginal L1 above .02 in {k}: {marg.tolist()}")
            nearest = torch.cdist(x[k],real[k]).argmin(1).cpu()
            field = len(ids)*(cross@real[k]-self_plan@ref[k])
            weights = cross/cross.sum(1,keepdim=True)
            metrics[k] = dict(epsilon=eps, marginal_l1=marg.tolist(), w_field_mean_l2=float(field.norm(dim=1).mean()),
                              effective_real=float(weights.square().sum(1).reciprocal().mean()),
                              nearest_clip_indices=ids[nearest].tolist(), nearest_actions=labels[nearest].tolist())
            if c.get("sinkhorn_policy"):
                metrics[k]["solver"] = {role: stats[f"{k}/{role}"] for role in ("cross", "self")}
            if c["method"] == "drifting":
                scale = torch.cdist(x[k],torch.cat((real[k],x[k]))).mean()/math.sqrt(x[k].shape[1])
                metrics[k]["drift_displacement_rms"] = float(scale.clamp_min(.001)*drifting_loss(x[k],real[k]).sqrt())
        return dict(kind="group_probe", groups=metrics)

    def evaluate(self,n):
        step = self.c["offset"]+self.step
        name = f"clips-{step:06d}.gif"
        gif(self.path/name, generate(self.ema,8,self.c["rng_seeds"]["gallery"]),2)
        metrics = self.score(self.ema,self.c,"validation",n)
        return dict(global_step=step,gallery=name,**metrics)
