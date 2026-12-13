"""Recheck the balanced pilot at 1500 updates and test a 4500-update matched budget."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.m1_common import Trial, provenance, rng, setup, write_json
from experiments.m1_pilot import metrics
from src.synthetic import ring


def main(pilots, output):
    setup("cpu")
    output.mkdir(parents=True, exist_ok=False)
    source = provenance(__file__, "cpu")
    source["source_sha256"]["experiments/m1_pilot.py"] = hashlib.sha256(
        Path(__file__).with_name("m1_pilot.py").read_bytes()).hexdigest()
    target = ring(2, .25)
    real, _ = target.sample(4096, rng("evaluation_data"))
    z = torch.randn(len(real), 128, generator=rng("evaluation_latent"))
    angles = torch.arange(32) * (math.pi / 32)
    directions = torch.stack((angles.cos(), angles.sin()))
    write_json(output / "environment.json", source)
    for method in ("wflow", "drifting"):
        run_dir = output / method
        run_dir.mkdir()
        base = pilots / f"balanced-{method}"
        config = json.loads((base / "config.json").read_text())
        config.update(parent_run_id=config.pop("run_id"), steps=4500, checkpoints=[1500, 3000, 4500])
        identity = json.dumps([config, source["source_sha256"]], sort_keys=True).encode()
        config["run_id"] = hashlib.sha256(identity).hexdigest()
        write_json(run_dir / "config.json", config)
        trial = Trial(target, method, "cpu", **{k: config[k] for k in ("batch", "width", "epsilon", "iterations", "lr")})
        record = dict(status="running", run_id=config["run_id"], checkpoints=[])
        write_json(run_dir / "metrics.json", record)
        clouds = {}
        training_s = 0.
        for step in config["checkpoints"]:
            begin = perf_counter()
            for _ in range(1500):
                if not torch.isfinite(trial.step()):
                    raise FloatingPointError("Nonfinite training loss")
            training_s += perf_counter() - begin
            with torch.no_grad():
                points = trial.model(z)
                if step == 1500:
                    with np.load(base / "samples.npz") as saved:
                        torch.testing.assert_close(points, torch.from_numpy(saved["step_1500"]))
                values = metrics(points, real, target, directions)
            record["checkpoints"].append(dict(step=step, training_s=training_s, **values))
            clouds[f"step_{step}"] = points.numpy()
            write_json(run_dir / "metrics.json", record)
        np.savez_compressed(run_dir / "samples.npz", **clouds)
        torch.save(trial.model.state_dict(), run_dir / "generator.pt")
        record.update(status="completed", real_counts=trial.counts.tolist())
        write_json(run_dir / "metrics.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.pilots, args.output)
