"""Read committed evaluation records offline and compare measured budgets."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from experiments.configuration import ROOT, digest, read, suite
from experiments.registry import now, observed_status, save, sha


def select(curve, field, budget):
    if not curve or budget < curve[0][field] or budget > curve[-1][field]:
        return None
    if field == "training_seconds":
        return next(r for r in reversed(curve) if r[field] <= budget)
    return next((r for r in curve if r[field] == budget), None)


def table(path, rows, columns):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def committed(path, manifest):
    remaining = manifest.get("committed_bytes",0)
    if remaining:
        with path.open("rb") as f:
            while remaining:
                line = f.readline(remaining)
                if not line.endswith(b"\n"):
                    raise ValueError(f"Truncated committed record in {path}")
                remaining -= len(line)
                row = json.loads(line)
                if row["run_id"] != manifest["run_id"] or row["step"] > manifest["completed_steps"]:
                    raise ValueError(f"Incompatible metric record in {path}")
                yield row


IDENTITY = ["id","phase","tag","method","seed_id","dimension","batch","minority_mass","status"]
METRICS = ["step","real_observations","training_seconds","n","tv","sliced_w1","rejected","observed",
           "half_target","minority_mass_estimate","minority_recovery","minority_absolute_error","gated_tv"]


def flatten(e):
    g = e["generated"]
    rare = g["minority"][-1]
    return {k:e[k] for k in METRICS[:3]} | {k:g[k] for k in METRICS[3:9]} | dict(
        minority_mass_estimate=rare["mass"], minority_recovery=rare["recovery"],
        minority_absolute_error=rare["absolute_error"], gated_tv=g["gated_tv_vs_reference"])


def aggregate(root, out, planned=None, budgets=()):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory to preserve existing reports")
    if planned is None:
        configs = [(p.parent.name,read(p.parent/"config.json")) for p in sorted(root.glob("*/manifest.json"))]
    else:
        configs = [(j.id,j.config) for j in planned]
    out.mkdir(parents=True,exist_ok=True)
    summary, curves, modes, aligned = [], [], [], []
    plots = defaultdict(list)
    replications = defaultdict(list)
    inputs = []
    for run_id,c in configs:
        path = root/run_id
        m = read(path/"manifest.json") if (path/"manifest.json").exists() else {}
        status = observed_status(root,m) if m else "unregistered"
        if m and (m["config_sha256"] != digest(c) or m["run_id"] != run_id):
            raise ValueError(f"Manifest/config mismatch in {path}")
        inputs.append(dict(id=run_id,status=status,manifest_digest=digest(m) if m else None,
                           config_digest=digest(c),committed_bytes=m.get("committed_bytes",0),
                           metrics_sha256=m.get("artifacts",{}).get("metrics_sha256")))
        ident = {k:c[k] for k in IDENTITY if k in c} | dict(id=run_id,status=status)
        ev = [r for r in committed(path/"metrics.jsonl",m) if r["kind"]=="evaluation"]
        curve = [flatten(r) for r in ev]
        complete = status=="completed"
        if complete and sha(path/"metrics.jsonl") != m["artifacts"]["metrics_sha256"]:
            raise ValueError(f"Metrics checksum mismatch in {path}")
        if complete and (not ev or ev[-1]["step"]!=c["steps"] or ev[-1]["generated"]["n"]!=c["final_samples"]):
            raise ValueError(f"Missing final evaluation in {path}")
        summary.append(ident | (curve[-1] if complete else {}) | dict(completed_steps=m.get("completed_steps",0),
                       reason=m.get("error",m.get("reason")), **m.get("elapsed",{})))
        if complete:
            curves.extend(ident | r for r in curve)
            final = ev[-1]
            for k,p in enumerate(c["probabilities"]):
                g,ref = final["generated"], final["reference"]
                modes.append(ident | dict(mode=k,target=p,generated=g["mass"][k],count=g["counts"][k],
                             n=g["n"],accepted=g["accepted"],gated_count=g["gated_counts"][k],
                             accepted_mass_per_all=g["gated_counts"][k]/g["n"],
                             gated_generated=g["gated_mass"][k] if g["accepted"] else None,
                             gated_reference=ref["gated_mass"][k] if ref["accepted"] else None))
            common = {k:v for k,v in c.items() if k not in ("method","objective","protocol")}
            replicate = {k:v for k,v in c.items() if k not in ("seed_id","rng_seeds")}
            replications[digest([replicate,m["source"]["revision"]])].append((ident,curve[-1]))
            group = digest([common,m["source"]["revision"]])[:16]
            plots[group].append((ident,curve,g["mass"],c["probabilities"]))
        for axis,b in budgets:
            selected = select(curve,axis,b) if complete else None
            aligned.append(ident | dict(axis=axis,requested=b,available=bool(selected)) | (selected or {}))
    table(out/"runs.csv",summary,IDENTITY+METRICS+["completed_steps","reason","evaluation_seconds","io_seconds","wall_seconds"])
    table(out/"curves.csv",curves,IDENTITY+METRICS)
    table(out/"modes.csv",modes,IDENTITY+["mode","target","generated","count","n","accepted","gated_count","accepted_mass_per_all","gated_generated","gated_reference"])
    table(out/"budgets.csv",aligned,IDENTITY+["axis","requested","available"]+METRICS)
    seeds = []
    for group,members in replications.items():
        identity = {k:v for k,v in members[0][0].items() if k not in ("id","seed_id","status")}
        for metric in ("tv","sliced_w1","rejected","minority_recovery","minority_absolute_error"):
            values = [r[metric] for _,r in members]
            seeds.append(identity | dict(group=group,metric=metric,runs=len(values),mean=statistics.mean(values),
                         sample_sd=statistics.stdev(values) if len(values)>1 else None,
                         seed_ids=" ".join(str(i["seed_id"]) for i,_ in members)))
    table(out/"seed-summary.csv",seeds,["group","phase","tag","method","dimension","batch","minority_mass",
          "metric","runs","seed_ids","mean","sample_sd"])
    if plots:
        plot(out,plots)
    save(out/"provenance.json",dict(created_at=now(),aggregator_sha256=sha(Path(__file__)),
                                    requested_budgets=list(budgets),inputs=inputs))
    return summary


def plot(out,groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for group,members in groups.items():
        fig,axes = plt.subplots(1,2,figsize=(9,3.4),layout="constrained")
        for ident,curve,mass,target in members:
            label = f"{ident['method']} {ident['id'][:7]}"
            axes[0].plot([r["step"] for r in curve],[r["tv"] for r in curve],".-",label=label)
            axes[1].plot(range(8),mass,"o-",label=label)
        axes[0].set(xlabel="Training updates",ylabel="Total variation (all samples)",ylim=(0,1))
        axes[1].plot(range(8),target,"k--",label="Target")
        axes[1].set(xlabel="Mode",ylabel="Final probability (all samples)",xticks=range(8),ylim=(0,None))
        for ax in axes:
            ax.legend(fontsize=8)
        fig.suptitle(f"{ident['phase']} · seed {ident['seed_id']} · d={ident['dimension']} · B={ident['batch']} · m={ident['minority_mass']:g}")
        fig.savefig(out/f"comparison-{group}.png",dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results/runs")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--suite",choices=read(ROOT/"configs/suites.json"))
    for axis,t in (("steps",int),("observations",int),("seconds",float)):
        parser.add_argument("--at-"+axis,type=t,nargs="+",default=[])
    args = parser.parse_args()
    budgets = [(k,v) for k,values in (("step",args.at_steps),("real_observations",args.at_observations),
                                      ("training_seconds",args.at_seconds)) for v in values]
    if any(not math.isfinite(v) or v<0 for k,v in budgets):
        parser.error("Budgets must be finite and nonnegative")
    aggregate(args.root,args.out,suite(args.suite) if args.suite else None,budgets)


if __name__ == "__main__":
    main()
