"""Bounded M1 timing and finite-L study. Run one backend at a time."""

import argparse
import math
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from experiments.m1_common import Trial, provenance, rng, setup, sync, write_json
from src.synthetic import ring
from src.transport import projection, residuals, sinkhorn_plan


def memory(device):
    # ru_maxrss is in bytes on Darwin. The high-water mark spans the whole process.
    record = dict(process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if device == "mps":
        record.update(mps_allocator_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory())
    return record


def training_window(trial, seconds):
    sync(trial.device)
    begin = perf_counter()
    elapsed, steps = 0., 0
    while elapsed < seconds:
        losses = torch.stack([trial.step() for _ in range(8)])
        sync(trial.device)
        if not torch.isfinite(losses).all().item():
            raise FloatingPointError("Nonfinite benchmark loss")
        steps += len(losses)
        elapsed = perf_counter() - begin
    return dict(steps=steps, seconds=elapsed, ms_per_step=1000*elapsed/steps,
                query_per_second=trial.batch*steps/elapsed, **memory(trial.device))


@torch.no_grad()
def timer(operation, device, repeats):
    operation()
    sync(device)
    times = []
    for _ in range(repeats):
        begin = perf_counter()
        operation()
        sync(device)
        times.append(1000*(perf_counter()-begin))
    return times


def bench_trial(device, method, batch, dimension, iterations, width, sustained=False):
    target = ring(dimension, .01)
    trial = Trial(target, method, device, batch, width, 1., iterations, .001)
    for _ in range(12):
        trial.step()
    windows = [training_window(trial, 6. if sustained else 1.) for _ in range(5 if sustained else 3)]
    x = trial.model(torch.randn(batch, 128, generator=rng("evaluation_latent")).to(device)).detach()
    real = target.sample(batch, rng("evaluation_data"))[0].to(device)
    ref = trial.model(torch.randn(batch, 128, generator=rng("control")).to(device)).detach()
    transport = {}
    if method == "wflow":
        def two_maps():
            return [projection(sinkhorn_plan(x, y, 1., iterations), y) for y in (real, ref)]
        transport["two_maps_ms"] = timer(two_maps, device, 9)
        transport["cross_self_L1"] = [residuals(sinkhorn_plan(x, y, 1., iterations)).tolist()
                                      for y in (real, ref)]
    # Eval includes the full forward, CPU transfer and 32 projected empirical W1s.
    latents = torch.randn(4096, 128, generator=rng("evaluation_latent"))
    reference = target.sample(4096, rng("evaluation_data"))[0]
    axes = torch.nn.functional.normalize(torch.randn(dimension, 32, generator=rng("control")), dim=0)
    def evaluate():
        samples = trial.model(latents.to(device)).cpu()
        return ((samples @ axes).sort(0).values - (reference @ axes).sort(0).values).abs().mean()

    return dict(method=method, batch=batch, dimension=dimension, iterations=iterations if method=="wflow" else None,
                width=width, parameters=sum(p.numel() for p in trial.model.parameters()), windows=windows,
                median_step_ms=median(w["ms_per_step"] for w in windows),
                evaluation_4096_ms=timer(evaluate, device, 5), **transport)


@torch.no_grad()
def marginal_study(device):
    """Same four independent query/destination batch pairs for every setting at each d."""
    rows = []
    for dimension in (2, 128):
        target = ring(dimension, .01)
        gen, data = rng("query"), rng("data")
        pairs = [(target.sample(64, gen)[0].to(device), target.sample(64, data)[0].to(device))
                 for _ in range(4)]
        for epsilon in (.25, 1., 2.):
            for iterations in (10, 40, 80, 160):
                records = []
                for x, y in pairs:
                    def solve():
                        return sinkhorn_plan(x, y, epsilon, iterations)
                    times = timer(solve, device, 3)
                    plan = solve()
                    row, col = residuals(plan).tolist()
                    computed = (plan @ y) / plan.sum(1, keepdim=True)
                    delta = (projection(plan, y) - computed).square().sum(1).mean().sqrt().item()
                    if not all(map(math.isfinite, (row, col, delta))):
                        raise FloatingPointError("Nonfinite marginal diagnostic")
                    records.append(dict(row_l1=row, column_l1=col, rms_map_difference=delta,
                                        solve_ms=median(times)))
                rows.append(dict(dimension=dimension, epsilon=epsilon, iterations=iterations, pairs=records))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "mps"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    setup(args.device)
    args.directory.mkdir(parents=True, exist_ok=False)
    data = provenance(__file__, args.device)
    data.update(status="running", lr=.001, optimizer="Adam", epsilon=1., eta=1., latent_dim=128, depth=3,
                activation="SiLU", minority_mass=.01, temperatures=[.02,.05,.2], warmup_updates=12, cases=[])
    path = args.directory / "benchmark.json"
    write_json(path, data)
    # First case gets five 6-second windows. Others get three 1-second windows.
    cases = [(64,2,40,128), (64,2,10,128), (64,2,80,128), (32,2,40,128),
             (128,2,40,128), (64,32,40,128), (64,128,40,128), (64,2,40,256)]
    for method, settings in (("wflow", cases), ("drifting", [cases[0], cases[6]])):
        for idx, case in enumerate(settings):
            result = bench_trial(args.device, method, *case, sustained=idx == 0)
            data["cases"].append(result)
            write_json(path, data)
            print(args.device, method, case, round(result["median_step_ms"], 3), "ms/update", flush=True)
    data["marginals"] = marginal_study(args.device)
    data["status"] = "completed"
    write_json(path, data)


if __name__ == "__main__":
    main()
