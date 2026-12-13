"""Re-score the learning pilot and audit the two transport plans on fixed particles."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from experiments.aggregate import committed, table
from experiments.configuration import ROOT, read, suite
from experiments.evaluate_checkpoint import score
from experiments.evaluation import stream
from experiments.registry import save, sha
from experiments.synthetic_task import SyntheticTask
from src.transport import projection, residuals, sinkhorn_plan


@torch.inference_mode()
def probe(task):
    c = task.c
    def generated(key):
        z = torch.randn(c["batch"], c["latent_dim"], generator=stream(c, key))
        return task.model(z)
    x = generated("diagnostic_query")
    real, _ = task.target.sample(c["batch"], stream(c, "diagnostic_data"))
    ref = generated("diagnostic_reference")
    fields, rows = {}, []
    for iterations in (80, 160):
        times = []
        for _ in range(3):
            start = perf_counter()
            cross = sinkhorn_plan(x, real, c["objective"]["epsilon"], iterations)
            self_plan = sinkhorn_plan(x, ref, c["objective"]["epsilon"], iterations)
            fields[iterations] = projection(cross, real) - projection(self_plan, ref)
            times.append(perf_counter()-start)
        cr, cc = residuals(cross).tolist()
        sr, sc = residuals(self_plan).tolist()
        rows.append(dict(iterations=iterations, cross_row=cr, cross_col=cc,
                         self_row=sr, self_col=sc, two_maps_seconds=median(times)))
    diff = fields[80] - fields[160]
    for r in rows:
        r["field_change_rms_per_coordinate"] = diff.square().mean().sqrt().item()
        r["field_relative_change"] = (diff.norm()/fields[160].norm().clamp_min(1e-12)).item()
    return rows


def review(root, out, name, flagged_only=False):
    begin = perf_counter()
    jobs = suite(name)
    out.mkdir(exist_ok=True, parents=True)
    probes, learning = [], []
    for j in jobs:
        path, c = root/j.id, j.config
        m = read(path/"manifest.json")
        if (m["status"] != "completed" or sha(path/"metrics.jsonl") != m["artifacts"]["metrics_sha256"]
                or sha(path/m["artifacts"]["final_checkpoint"]) != m["artifacts"]["final_sha256"]):
            raise ValueError(f"Expected a verified complete pilot at {path}")
        rows = [r for r in committed(path/"metrics.jsonl", m) if r["kind"] != "train"]
        final = rows[-1]
        assert final["kind"] == "evaluation" and final["step"] == c["steps"]
        identity = dict(id=j.id, method=c["method"], dimension=c["dimension"], target=c["minority_mass"])
        points = [(c["steps"], final)]
        if c["steps"] == 9000 and not flagged_only:
            scored = out/f"{j.id}-4500.json"
            if not scored.exists():
                score(path.resolve(), 4500, scored.resolve())
            mid = read(scored)
            assert mid["run_id"] == j.id and mid["checkpoint_sha256"] == sha(path/"step-4500.pt")
            points.insert(0,(4500,mid["metrics"]))
        for step,e in points:
            g,ref = e["generated"],e["reference"]
            gr = sum(g["gated_counts"][6:])/g["n"]
            rr = sum(ref["gated_counts"][6:])/ref["n"]
            learning.append(identity | dict(step=step, n=g["n"], rejection=g["rejected"],
                            reference_rejection=ref["rejected"], sw1=g["sliced_w1"], tv=g["tv"],
                            minority=g["minority"][2]["mass"], accepted_minority_per_all=gr,
                            accepted_recovery_vs_real=gr/rr if rr else None))
        if c["method"] != "wflow":
            continue
        logged = {r["step"]:r["plans"] for r in rows if r["kind"]=="transport_probe"}
        triggered = {s for s,plans in logged.items() if any(
            p["row_l1"] > .02 or p["col_l1"] > .0001 for p in plans.values())}
        # Use the nearest retained checkpoint below each requested step, then replay
        # only missing updates. Recovered probes must agree with the original log.
        task = SyntheticTask(c)
        last = -1
        steps = triggered | set(c["retained_steps"])
        if flagged_only:
            # Bound production replay to the largest threshold-relative violation per run.
            def severity(step):
                return max(max(v["row_l1"]/.02,v["col_l1"]/.0001) for v in logged[step].values())
            steps = [max(triggered,key=severity)] if triggered else []
        for step in sorted(steps):
            anchor = max(s for s in c["retained_steps"] if s <= step)
            if anchor > last:
                cp = torch.load(path/f"step-{anchor}.pt", map_location="cpu", weights_only=True)
                assert cp["run_id"] == j.id and cp["step"] == anchor
                task.restore(cp["task"])
                last = anchor
            for s in range(last+1,step+1):
                task.train(s)
            last = step
            comparisons = probe(task)
            if step in logged:
                for kind in ("cross","self"):
                    assert abs(comparisons[0][kind+"_row"]-logged[step][kind]["row_l1"]) < 1e-6
            for comparison in comparisons:
                probes.append(identity | dict(step=step,triggered=step in triggered) | comparison)
    if not flagged_only:
        table(out/"matched-evaluations.csv",learning,list(learning[0]))
    if probes:
        table(out/"fixed-probe.csv",probes,list(probes[0]))
    if flagged_only:
        save(out/"audit.json",dict(suite=name,planned_runs=len(jobs),runs_with_trigger=len(probes)//2,
             selection="Largest threshold-relative marginal violation per flagged run",rows=len(probes),
             wall_seconds=perf_counter()-begin))
        return
    if name == "m3-convergence":
        checks = []
        for j in jobs:
            parent = next(p for p in suite("m3-pilot") if p.group=="learning" and
                          all(p.config[k]==j.config[k] for k in ("method","dimension","minority_mass","seed_id")))
            digests, galleries = [], []
            for trial in (parent,j):
                base = root/trial.id
                signature = hashlib.sha256()
                for row in committed(base/"metrics.jsonl",read(base/"manifest.json")):
                    if row["step"] > parent.config["steps"]:
                        break
                    if row["kind"] == "train":
                        signature.update(json.dumps([row[k] for k in ("step","loss","real_counts","missing_batch_fractions")]).encode())
                    if row["kind"]=="evaluation" and row["step"]==parent.config["steps"]:
                        galleries.append(row["gallery_xy"])
                digests.append(signature.hexdigest())
            if digests[0]!=digests[1] or len(galleries)!=2 or galleries[0]!=galleries[1]:
                raise ValueError("Expected the same pilot trajectory through update 9000")
            checks.append(dict(parent=parent.id,extension=j.id,method=j.config["method"],steps=parent.config["steps"],
                               training_records_sha256=digests[0],identical_gallery=True))
        save(out/"shared-prefix.json",checks)
    if name == "m3-pilot":
        pairs = [(a,b) for a,b in zip(learning,learning[1:]) if a["id"]==b["id"]]
        assert len(pairs)==4
        improves = any(a["rejection"]-a["reference_rejection"]>.10
                       and a["rejection"]-b["rejection"]>=.05 and b["sw1"]<a["sw1"] for a,b in pairs)
        worse = any(b["rejection"]-a["rejection"]>=.05 for a,b in pairs)
        excess = [b["target"] for _,b in pairs if b["rejection"]-b["reference_rejection"]>.10]
        save(out/"decision-inputs.json",dict(improvement_criterion=improves,deterioration_veto=worse,
             selected_steps_before_compute_check=9000 if improves and not worse else 4500,
             convergence_target=max(excess) if excess else None,
             max_row={str(L):max(max(r["cross_row"],r["self_row"]) for r in probes if r["iterations"]==L)
                      for L in (80,160)},max_column=max(max(r["cross_col"],r["self_col"]) for r in probes),
             triggered_probes=sum(r["triggered"] for r in probes if r["iterations"]==80)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results/runs")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--suite",default="m3-pilot")
    parser.add_argument("--flagged-only",action="store_true")
    a = parser.parse_args()
    review(a.root,a.out,a.suite,a.flagged_only)
