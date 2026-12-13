"""Bounded CLI acceptance exercise. Writes the smoke registry and audit to a fresh path."""
import argparse
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic, sleep

import torch

from experiments.aggregate import committed
from experiments.configuration import read, suite
from experiments.registry import save, sha


def cli(root, action, *args):
    return [sys.executable, "-m", "experiments.run", action, "--root", str(root), *args]


def invoke(root, action, *args):
    return subprocess.run(cli(root,action,*args), capture_output=True, text=True,
                          timeout=45, check=True).stdout


def verify(out):
    out.mkdir(parents=True,exist_ok=False)
    root = out/"smoke"
    jobs = suite("smoke")
    options = ("--suite","smoke")
    plan = json.loads(invoke(root,"dry-run",*options))
    assert plan["counts"] == {"pending":2} and not root.exists()
    log = root/jobs[0].id/"metrics.jsonl"
    with subprocess.Popen(cli(root,"run",*options),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as proc:
        try:
            deadline = monotonic()+30
            while monotonic() < deadline and proc.poll() is None:
                if log.exists() and log.stat().st_size:
                    proc.send_signal(signal.SIGTERM)
                    break
                sleep(.002)
            output, error = proc.communicate(timeout=15)
            if proc.returncode != 143:
                raise RuntimeError(f"Expected signal stop. Exit {proc.returncode}: {output} {error}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    stopped = json.loads(invoke(root,"inspect",*options))
    assert stopped["counts"] == {"interrupted":1,"pending":1}
    step = stopped["jobs"][0]["completed_steps"]
    assert 0 < step < jobs[0].config["steps"]
    resumed = invoke(root,"run",*options)
    before = {f:sha(f) for f in root.glob("*/*") if f.is_file()}
    skipped = invoke(root,"run",*options)
    assert skipped.count("(skipped)") == 2 and before == {f:sha(f) for f in before}
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp)/"uninterrupted"
        invoke(reference,"run",*options)
        for j in jobs:
            paths = [r/j.id for r in (root,reference)]
            states = [torch.load(p/"latest.pt",map_location="cpu",weights_only=True)["task"] for p in paths]
            for k,v in states[0]["model"].items():
                assert torch.equal(v,states[1]["model"][k])
            def scientific_rows(path):
                omit = {"training_seconds","inference_seconds","inference_samples_per_second",
                        "full_batch_latency_seconds_q25_median_q75"}
                return [{k:v for k,v in row.items() if k not in omit}
                        for row in committed(path/"metrics.jsonl",read(path/"manifest.json"))]
            assert scientific_rows(paths[0]) == scientific_rows(paths[1])
            m = read(paths[0]/"manifest.json")
            checks.append(dict(id=j.id,method=j.config["method"],status=m["status"],attempts=m["attempt"],
                               steps=m["completed_steps"],exact_cpu_weights_and_scientific_rows=True))
    save(out/"verification.json",dict(signal="SIGTERM",exit_code=143,interrupted_after=step,
             queue_after_signal=stopped["counts"],resume_stdout=resumed.strip().splitlines(),
             skip_stdout=skipped.strip().splitlines(),skip_preserved_all_artifact_hashes=True,runs=checks))
    print(json.dumps(read(out/"verification.json"),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    verify(parser.parse_args().out)
