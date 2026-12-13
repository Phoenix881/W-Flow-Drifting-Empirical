"""Fixed-reference evaluation in a supervised representation independent of training."""
import numpy as np
import torch

from experiments.evaluation import stream, wilson
from src.mnist.inference import generate


def mass_summary(logits, prior):
    confidence, predictions = logits.softmax(1).max(1)
    counts = predictions.bincount(minlength=10)
    accepted = predictions[confidence >= .8].bincount(minlength=10)
    total = len(logits)
    freq = counts.double()/total
    return dict(n=total, counts=counts.tolist(), mass=freq.tolist(), accepted_counts=accepted.tolist(),
                accepted_n=int(accepted.sum()), rejected_fraction=1-int(accepted.sum())/total,
                mass_among_accepted=(accepted/accepted.sum()).tolist() if accepted.sum() else None,
                accepted_mass_all_draws=(accepted/total).tolist(), mean_confidence=confidence.mean().item(),
                mass_wilson95=[wilson(int(k),total) for k in counts],
                coverage_half_target=int((freq >= .5*prior).sum()), presence=int((counts>0).sum()),
                tv_to_target=.5*float((freq-prior).abs().sum()))


def moments(features):
    x = features.numpy().astype(np.float64)
    return x.mean(0), np.cov(x, rowvar=False)


def frechet(left, right):
    mu, a = moments(left)
    nu, b = moments(right)
    eig, v = np.linalg.eigh(a)
    root = (v * np.sqrt(eig.clip(0))) @ v.T
    middle = root @ b @ root
    cross = np.sqrt(np.linalg.eigvalsh((middle+middle.T)/2).clip(0)).sum()
    return max(0., float(np.square(mu-nu).sum()+np.trace(a)+np.trace(b)-2*cross))


@torch.inference_mode()
def evaluate(model, reader, part, c, n, split):
    ids = part.balanced_reference(n, stream(c,"evaluation_data"))
    control_ids = part.balanced_reference(n, stream(c,"evaluation_control"))
    fake = generate(model,n,c["rng_seeds"]["evaluation_latent"])
    def features(batches):
        return torch.cat([reader.features(batch) for batch in batches])
    g = features(fake.split(128))
    r = features(part.pixels(i) for i in ids.split(128))
    control = features(part.pixels(i) for i in control_ids.split(128))
    logits = reader.head(g)
    classes = logits.argmax(1)
    by_class = []
    for i in range(10):
        predicted, real = g[classes==i], r[part.labels[ids]==i]
        by_class.append(dict(digit=i, generated_n=len(predicted), real_n=len(real),
                             generated_trace_cov=float(predicted.var(0).sum()) if len(predicted)>1 else None,
                             real_trace_cov=float(real.var(0).sum()) if len(real)>1 else None,
                             squared_centroid_distance=float((predicted.mean(0)-real.mean(0)).square().sum())
                             if len(predicted)>1 else None))
    prior = torch.tensor(c["prior"],dtype=torch.float64)
    return dict(split=split, n=n, reference_unique=len(ids.unique()), reference_counts=part.labels[ids].bincount(minlength=10).tolist(),
                generated=mass_summary(logits,prior), real=mass_summary(reader.head(r),prior),
                feature_frechet=frechet(g,r), real_control_frechet=frechet(control,r), by_class=by_class)
