"""Read the diagnostic return and replay its 250 uncommitted draws in memory on native MPS."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from time import perf_counter

import torch

from experiments.configuration import ROOT, read
from experiments.evaluation import stream
from experiments.kth_recovery import FILES, POLICY
from experiments.kth_v2 import ASSETS
from experiments.registry import machine, sha
from src.kth.data import CACHE, Clips
from src.mnist.task import check_device
from src.visual_v2.balanced import checked_plans
from src.visual_v2.models import ActionNet
from src.visual_v2.task import GeneratorTask, Geometry


def replay(mode):
    torch.set_num_threads(2)
    check_device("mps")
    folder = ROOT/"artifacts/diagnostics/KTH-V2-failure-diagnostics"
    for name, expected in read(folder/"SHA256SUMS.json").items():
        if sha(folder/name) != expected:
            raise ValueError("Diagnostic file changed: " + name)
    path = folder/"failed-run"
    c = read(path/"config.json")
    if sha(CACHE/"prepared.json") != c["prepared_sha256"] or sha(path/"latest.pt") != FILES["latest.pt"]:
        raise ValueError("Replay inputs differ from the archived run")
    for name, checksum in read(CACHE/"prepared.json")["files"].items():
        if sha(CACHE/name) != checksum:
            raise ValueError("Replay clip cache differs: " + name)
    data = Clips(64)
    weights, = [p for p in ASSETS.glob("encoder-*/weights.pt") if sha(p) == c["assets"]["encoder"]]
    net = ActionNet().to("mps").eval().requires_grad_(False)
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    geom = Geometry(data, net, "groups", c["weights"], "mps")
    geom.scales = c["group_scales"]  # Use the operator's exact frozen calibration.
    if mode == "revised":
        c["sinkhorn_policy"] = POLICY
    cp = torch.load(path/"latest.pt", weights_only=True, map_location="cpu")
    tail = (path/"metrics.jsonl").read_bytes()[cp["offset"]:].splitlines()
    if len(tail) != 250:
        raise ValueError("Expected 250 uncommitted training draws")
    retries = Counter()
    worst, loss_difference = 0., 0.
    with tempfile.TemporaryDirectory() as tmp:
        task = GeneratorTask(c, data, geom, None, Path(tmp))
        task.restore(cp["task"])
        start = perf_counter()
        for step, raw in enumerate(tail, cp["step"]+1):
            old = json.loads(raw)
            trained = task.train(step)
            if old["step"] != step or old["real_clip_indices"] != trained["real_clip_indices"]:
                raise ValueError("Training draw differs at update " + str(step))
            loss_difference = max(loss_difference, abs(old["loss"]-trained["loss"]))
            for k, info in trained.get("sinkhorn_retries", {}).items():
                retries[k+"@"+str(info["iterations"])] += 1
            worst = max(worst, trained.get("max_marginal_l1", 0.))
        with torch.no_grad():
            x = geom.raw(task.draw(stream(c, "diagnostic_query")))
            ref = geom.raw(task.draw(stream(c, "diagnostic_reference")))
            ids, _ = data.draw("train", c["batch"], stream(c, "diagnostic_data"))
            _, stats = checked_plans(x, geom.real(ids, "mps"), ref, geom.scales, c["epsilon_ratio"],
                                     c["iterations"], POLICY)
        if mode == "revised":
            task.diagnose()  # Exercise the actual scheduled diagnostic independently.
        chip = machine()[0]["hardware"].removeprefix("arm64 Apple ")
        return dict(mode=mode, device=f"{chip} native MPS FP32", checkpoint=FILES["latest.pt"], matched_draws=len(tail),
                    seconds=perf_counter()-start, max_loss_difference_from_logged_tail=loss_difference,
                    retry_counts=dict(retries), max_accepted_training_l1=worst if mode=="revised" else None,
                    step_3250_probe=stats, resources=task.resources())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("original", "revised"))
    print(json.dumps(replay(parser.parse_args().mode), indent=2))
