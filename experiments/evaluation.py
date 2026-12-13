"""Chunked ring evaluation. The informative plane determines assignments and gating."""
import math
from time import perf_counter

import numpy as np
import torch


def stream(config, name):
    return torch.Generator(device="cpu").manual_seed(config["rng_seeds"][name])


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = p + z*z / (2*n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    scale = 1 + z*z/n
    return [max(0., (center-radius)/scale), min(1., (center+radius)/scale)]


class ModeCounts:
    def __init__(self, mixture):
        self.centers = mixture.centers[:, :2]
        self.p = mixture.probabilities.double()
        self.sigma = mixture.sigma
        self.count = torch.zeros(8, dtype=torch.long)
        self.accepted = self.count.clone()
        self.total = torch.zeros(8, 2, dtype=torch.float64)
        self.squares = self.total.clone()
        self.noise = torch.zeros(mixture.centers.shape[1]-2, dtype=torch.float64)
        self.noise_sq = self.noise.clone()

    def add(self, x):
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite evaluation sample")
        distance, label = torch.cdist(x[:, :2], self.centers).min(1)
        gate = distance <= self.sigma * math.sqrt(-2 * math.log(.01))
        self.count += label.bincount(minlength=8)
        self.accepted += label[gate].bincount(minlength=8)
        delta = (x[:, :2] - self.centers[label]).double()
        self.total.index_add_(0, label, delta)
        self.squares.index_add_(0, label, delta.square())
        nuisance = x[:, 2:].double()
        self.noise += nuisance.sum(0)
        self.noise_sq += nuisance.square().sum(0)
        return label

    def summary(self):
        n = int(self.count.sum())
        kept = int(self.accepted.sum())
        mass = self.count.double() / n
        within = []
        for k, count in enumerate(self.count.tolist()):
            mean = self.total[k] / max(1, count)
            sd = ((self.squares[k] - count * mean.square()) / max(1, count-1)).clamp_min(0).sqrt()
            within.append(dict(count=count, center_offset=mean.tolist() if count else None,
                               axis_sd=sd.tolist() if count >= 2 else None))
        minority = []
        for modes in ([6], [7], [6, 7]):
            count = int(self.count[modes].sum())
            target = float(self.p[modes].sum())
            minority.append(dict(modes=modes, count=count, mass=count/n, recovery=count/n/target,
                                 absolute_error=abs(count/n-target), wilson95=wilson(count, n)))
        mean = self.noise / n
        sd = ((self.noise_sq - n*mean.square())/max(1,n-1)).clamp_min(0).sqrt()
        return dict(n=n, counts=self.count.tolist(), mass=mass.tolist(), accepted=kept,
                    gated_counts=self.accepted.tolist(), gated_mass=(self.accepted.double()/kept).tolist() if kept else None,
                    rejected=1-kept/n, within=within, minority=minority, tv=float((mass-self.p).abs().sum()/2),
                    observed=int((self.count>0).sum()), half_target=int((mass>=self.p/2).sum()),
                    nuisance_mean=mean.tolist(), nuisance_sd=sd.tolist() if n>=2 else None)


@torch.inference_mode()
def evaluate(model, mixture, c, n):
    model.eval()
    device, dim, projections = c["device"], c["dimension"], c["projections"]
    if dim == 2:
        angle = torch.arange(projections) * (math.pi / projections)
        directions = torch.stack((angle.cos(), angle.sin()))
    else:
        directions = torch.randn(dim, projections, generator=stream(c, "projections"))
        directions = torch.nn.functional.normalize(directions, dim=0)
    names = ("generated", "reference", "control")
    stats = {name: ModeCounts(mixture) for name in names}
    # Sort contiguous projection vectors in place. Memory scales with N times P.
    projected = {name: np.empty((projections, n), np.float32) for name in names}
    latent = stream(c, "evaluation_latent")
    real_rng, control_rng = stream(c, "evaluation_data"), stream(c, "evaluation_control")
    warmup = torch.zeros(min(n,c["chunk"]),c["latent_dim"],device=device)
    model(warmup)
    sync(device)
    forward_seconds = 0.
    full_batch_times = []
    misassigned = 0
    batches = 0
    for start in range(0, n, c["chunk"]):
        end = min(start+c["chunk"], n)
        size = end-start
        z = torch.randn(size, c["latent_dim"], generator=latent).to(device)
        sync(device)
        before = perf_counter()
        fake = model(z)
        sync(device)
        seconds = perf_counter()-before
        forward_seconds += seconds
        if size == min(n,c["chunk"]):
            full_batch_times.append(seconds)
        batches += 1
        real, labels = mixture.sample(size, real_rng)
        control, _ = mixture.sample(size, control_rng)
        for name, x in zip(names, (fake.cpu(), real, control)):
            assigned = stats[name].add(x)
            projected[name][:, start:end] = (x @ directions).T.numpy()
            if name == "reference":
                misassigned += int((assigned != labels).sum())
    for values in projected.values():
        values.sort(axis=1)
    def distance(name):
        return float(np.mean([np.abs(a-b).mean(dtype=np.float64) for a,b in
                              zip(projected[name], projected["reference"])]))
    metrics = {name: stats[name].summary() for name in names}
    for name in ("generated", "control"):
        metrics[name]["sliced_w1"] = distance(name)
        p, q = metrics[name]["gated_mass"], metrics["reference"]["gated_mass"]
        metrics[name]["gated_tv_vs_reference"] = sum(abs(a-b) for a,b in zip(p,q))/2 if p and q else None
    gallery = torch.randn(c["gallery_size"], c["latent_dim"], generator=stream(c, "gallery"))
    metrics.update(gallery_xy=model(gallery.to(device))[:, :2].cpu().tolist(),
                   reference_assignment_errors=misassigned, inference_seconds=forward_seconds,
                   inference_samples_per_second=n/forward_seconds, inference_batch_calls=batches,
                   full_batch_latency_seconds_q25_median_q75=np.quantile(full_batch_times,[.25,.5,.75]).tolist(),
                   full_batch_size=min(n,c["chunk"]), timed_full_batches=len(full_batch_times),
                   neural_evaluations_per_sample=1)
    return metrics
