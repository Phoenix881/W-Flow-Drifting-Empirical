"""Six paired CPU smoke runs on independent analytic training and evaluation draws."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.m1_common import Trial, provenance, rng, setup, write_json
from src.synthetic import Mixture, ring


def metrics(samples, real, mixture, directions):
    projected = (samples @ directions).sort(0).values
    reference = (real @ directions).sort(0).values
    distances, modes = torch.cdist(samples[:, :2], mixture.centers[:, :2]).min(1)
    probs = modes.bincount(minlength=len(mixture.centers)) / len(samples)
    return dict(sliced_w1=(projected - reference).abs().mean().item(),
                tv=(probs - mixture.probabilities).abs().sum().item() / 2,
                mass=probs.tolist(), mean=samples.mean(0).tolist(), sd=samples.std(0).tolist(),
                mean_nearest_distance=distances.mean().item(),
                rejected=(distances > mixture.sigma * math.sqrt(-2 * math.log(0.01))).float().mean().item())


def run(out):
    setup("cpu")
    out.mkdir(parents=True, exist_ok=False)
    source = provenance(__file__, "cpu")
    write_json(out / "environment.json", source)
    checkpoints = [0, 100, 500, 1500]
    targets = {"gaussian": Mixture(torch.tensor([[1.5, -1.]]), torch.ones(1), 0.7),
               "balanced": ring(2, 0.25), "imbalanced": ring(2, 0.01)}
    angles = torch.arange(32) * (math.pi / 32)
    directions = torch.stack((angles.cos(), angles.sin()))
    for name, target in targets.items():
        real, _ = target.sample(4096, rng("evaluation_data"))
        control, _ = target.sample(len(real), rng("control"))
        z = torch.randn(len(real), 128, generator=rng("evaluation_latent"))
        for method in ("wflow", "drifting"):
            run_dir = out / f"{name}-{method}"
            run_dir.mkdir()
            settings = dict(batch=64, width=128, epsilon=1., iterations=40, lr=0.001)
            config = dict(phase="pilot", method=method, target=name, centers=target.centers.tolist(),
                          probabilities=target.probabilities.tolist(), sigma=target.sigma,
                          steps=checkpoints[-1], checkpoints=checkpoints, evaluation_count=len(real),
                          latent_dim=128, depth=3, activation="SiLU", optimizer="Adam",
                          adam_betas=[0.9, 0.999], eta=1.0, temperatures=[0.02, 0.05, 0.2],
                          phase_device="cpu", seeds=source["seeds"], **settings)
            identity = json.dumps([config, source["source_sha256"]], sort_keys=True).encode()
            config["run_id"] = hashlib.sha256(identity).hexdigest()
            write_json(run_dir / "config.json", config)
            trial = Trial(target, method, "cpu", **settings)
            record = dict(status="running", run_id=config["run_id"],
                          parameters=sum(p.numel() for p in trial.model.parameters()),
                          real_control=metrics(control, real, target, directions), checkpoints=[])
            write_json(run_dir / "metrics.json", record)
            samples = {"target": real.numpy()}
            train_s = 0.
            for step in checkpoints:
                if step:
                    begin = perf_counter()
                    for _ in range(step - previous):
                        loss = trial.step()
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"{name} {method} nonfinite loss")
                    train_s += perf_counter() - begin
                begin = perf_counter()
                with torch.no_grad():
                    generated = trial.model(z)
                    values = metrics(generated, real, target, directions)
                record["checkpoints"].append(dict(step=step, training_s=train_s,
                                                   evaluation_s=perf_counter()-begin, **values))
                write_json(run_dir / "metrics.json", record)
                samples[f"step_{step}"] = generated.numpy()
                previous = step
            torch.save(trial.model.state_dict(), run_dir / "generator.pt")
            np.savez_compressed(run_dir / "samples.npz", **samples)
            record.update(status="completed", real_counts=trial.counts.tolist(), final_loss=loss.item())
            write_json(run_dir / "metrics.json", record)
            print(name, method, values, flush=True)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8), layout="constrained", sharex="row", sharey="row")
    for row, name in enumerate(("gaussian", "balanced", "imbalanced")):
        with np.load(out / f"{name}-wflow/samples.npz") as wf, np.load(out / f"{name}-drifting/samples.npz") as dr:
            clouds = [wf["target"], wf["step_0"], wf["step_1500"], dr["step_1500"]]
            for col, (ax, cloud) in enumerate(zip(axes[row], clouds)):
                ax.scatter(*cloud[:1024].T, s=2, alpha=0.45, linewidths=0)
                ax.set_aspect("equal")
                if row == 0:
                    ax.set_title(("Real", "Shared initialization", "W-Flow · 1500", "Drifting · 1500")[col])
            axes[row, 0].set_ylabel(name.capitalize())
    fig.savefig(out / "pilots.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args.directory)
    plot(args.directory)
