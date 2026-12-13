"""Bound the CPU cost of periodic and final evaluations, using untrained generators."""
import argparse
from pathlib import Path
from time import perf_counter

from experiments.configuration import job, source_files
from experiments.registry import environment, now, save, sha
from experiments.synthetic_task import SyntheticTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    rows = []
    configs = {}
    for dim in (2,128):
        j = job(dict(dimension=dim, minority_mass=.001, phase="benchmark", tag="m2-evaluation-cost"))
        configs[j.id] = j.config
        task = SyntheticTask(j.config)
        task.evaluate(1024)
        for n in (j.config["periodic_samples"], j.config["final_samples"]):
            for repeat in range(2):
                start = perf_counter()
                ev = task.evaluate(n)
                rows.append(dict(id=j.id, dimension=dim, samples=n, repeat=repeat,
                                 seconds=perf_counter()-start, resources=task.resources(),
                                 forward_seconds=ev["inference_seconds"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, dict(measured_at=now(), environment=environment(j.config), configs=configs,
                           source=source_files(), benchmark_sha256=sha(Path(__file__)), rows=rows))


if __name__ == "__main__":
    main()
