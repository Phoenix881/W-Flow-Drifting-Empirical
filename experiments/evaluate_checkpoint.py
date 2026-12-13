"""Re-evaluate a retained checkpoint at the configured final sample count."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from experiments.configuration import job, read
from experiments.registry import compatible_environment, environment, now, save, sha
from experiments.synthetic_task import SyntheticTask


def score(run, step, out):
    if out.exists() or out.is_relative_to(run):
        raise ValueError("Choose a fresh output file outside the run directory")
    m = read(run/"manifest.json")
    j = job(read(run/"config.json"))
    if j.id != m["run_id"] or not compatible_environment(m["environment"],environment(j.config)):
        raise ValueError("Restore the source and runtime recorded in the manifest")
    filename = m["artifacts"].get("retained",{}).get(str(step))
    if not filename:
        raise ValueError(f"Update {step} has no retained checkpoint")
    cp = torch.load(run/filename,map_location="cpu",weights_only=True)
    if cp["step"] != step or cp["run_id"] != j.id or cp["config"] != j.config:
        raise ValueError("Incompatible checkpoint")
    task = SyntheticTask(j.config)
    task.restore(cp["task"])
    start = perf_counter()
    metrics = task.evaluate(j.config["final_samples"])
    out.parent.mkdir(parents=True,exist_ok=True)
    save(out,dict(run_id=j.id,step=step,phase=j.config["phase"],checkpoint=filename,
                  checkpoint_sha256=sha(run/filename),evaluated_at=now(),
                  training_seconds=cp["elapsed"]["training_seconds"],
                  evaluation_seconds=perf_counter()-start,metrics=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--step",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    score(args.run_dir.resolve(),args.step,args.out.resolve())
