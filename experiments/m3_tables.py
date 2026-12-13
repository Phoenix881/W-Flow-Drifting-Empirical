"""Offline M3 evidence extraction, matched comparisons and seed-level summaries."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from experiments.aggregate import committed, select, table
from experiments.configuration import ROOT, digest, read, suite
from experiments.evaluate_checkpoint import score
from experiments.evaluation import stream, wilson
from experiments.registry import save, sha
from experiments.synthetic_task import SyntheticTask

GROUP = ("dimension", "batch", "target")
METRICS = ("raw_mass","recovery","absolute_error","accepted_per_all","gate_recovery","conditional_recovery","gate_absolute_error",
           "rejection","tv","sw1","observed","half_target","within_sd","within_bias","nuisance_sd",
           "nuisance_sd_mae","nuisance_mean_mae","step_ms","forward_samples_s","missing_6","missing_both",
           "cross_row_max","self_row_max","rss_mib","wall_seconds","evaluation_seconds","control_sw1","control_tv")
TIME_BUDGETS = (1., 2., 3.)


def write_rows(path, rows):
    if rows:
        table(path,rows,list(dict.fromkeys(key for row in rows for key in row)))


def ratio(a, b):
    return a / b if b else None


def measures(e, target):
    g, r = e["generated"], e["reference"]
    raw = sum(g["counts"][6:]) / g["n"]
    accepted = sum(g["gated_counts"][6:]) / g["n"]
    real_accepted = sum(r["gated_counts"][6:]) / r["n"]
    cond = ratio(sum(g["gated_counts"][6:]),g["accepted"])
    real_cond = ratio(sum(r["gated_counts"][6:]),r["accepted"])
    return dict(n=g["n"],raw_mass=raw,recovery=raw/target,absolute_error=abs(raw-target),
                accepted_per_all=accepted,reference_accepted_per_all=real_accepted,
                gate_recovery=ratio(accepted,real_accepted),gate_absolute_error=abs(accepted-real_accepted),conditional_mass=cond,
                conditional_recovery=ratio(cond,real_cond) if cond is not None else None,
                rejection=g["rejected"],reference_rejection=r["rejected"],tv=g["tv"],
                sw1=g["sliced_w1"],control_sw1=e["control"]["sliced_w1"],control_tv=e["control"]["tv"],
                observed=g["observed"],half_target=g["half_target"],gated_tv=g["gated_tv_vs_reference"])


def group_summary(rows, fields, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    result = []
    for values, members in groups.items():
        prefix = dict(zip(fields,values))
        for key in metrics:
            x = [m[key] for m in members if m.get(key) is not None]
            result.append(prefix | dict(metric=key,n_seeds=len(x),mean=mean(x) if x else None,
                                        sample_sd=stdev(x) if len(x)>1 else None))
    return result


def paired_differences(rows):
    pairs = defaultdict(dict)
    for r in rows:
        pairs[tuple(r[k] for k in (*GROUP,"seed"))][r["method"]] = r
    result = []
    for keys,methods in pairs.items():
        if set(methods) != {"wflow","drifting"}:
            raise ValueError(f"Incomplete production pair {keys}")
        w,d = methods["wflow"],methods["drifting"]
        if any(w.get(k) != d.get(k) for k in ("data_digest","reference_digest","query_rng_sha256","data_rng_sha256")):
            raise ValueError(f"Unmatched realized real streams in {keys}")
        diff = {k:w[k]-d[k] for k in METRICS if w.get(k) is not None and d.get(k) is not None}
        result.append(dict(zip((*GROUP,"seed"),keys)) | dict(wflow_id=w["id"],drifting_id=d["id"]) | diff)
    return result


@torch.inference_mode()
def checkpoint_samples(cp, config, count, gallery=False):
    task = SyntheticTask(config)
    task.model.load_state_dict(cp["task"]["model"])
    task.model.eval()
    noise = stream(config,"gallery" if gallery else "evaluation_latent")
    real_rng = stream(config,"evaluation_data")
    fake,real = [],[]
    for start in range(0,count,config["chunk"]):
        n = min(config["chunk"],count-start)
        fake.append(task.model(torch.randn(n,config["latent_dim"],generator=noise)))
        real.append(task.target.sample(n,real_rng)[0])
    return torch.cat(fake),torch.cat(real)


def covariance(samples):
    z = samples[:,2:].double()
    cov = torch.cov(z.T)
    nonconstant = cov.diag() > 0
    active = int(nonconstant.sum())
    rms = None
    if active >= 2:
        correlation = torch.corrcoef(z[:,nonconstant].T)
        mask = ~torch.eye(active,dtype=torch.bool)
        rms = correlation[mask].square().mean().sqrt().item()
    denom = float(len(cov)*cov.square().sum())
    return dict(offdiag_corr_rms=rms,constant_axes=len(cov)-active,
                normalized_effective_rank=ratio(float(cov.trace().square()),denom))


def extract(root, out, names):
    out.mkdir(parents=True,exist_ok=True)
    runs,curves,modes,probes,nuisance,budgets,gallery,manifest_refs = [],[],[],[],[],[],[],[]
    if "m3-core" in names:
        frozen = read(ROOT/"results/m3/production-freeze.json")
        planned = [dict(id=j.id,group=j.group,config=j.config) for j in suite("m3-core")]
        if planned != frozen["jobs"]:
            raise ValueError("Production queue differs from the recorded pre-launch freeze")
    seen_ids = set()
    for name in names:
        for j in suite(name):
            c, path = j.config,root/j.id
            if j.id in seen_ids:
                raise ValueError(f"Duplicate run {j.id}")
            seen_ids.add(j.id)
            m = read(path/"manifest.json")
            if (m["status"] != "completed" or m["run_id"]!=j.id or read(path/"config.json")!=c
                    or digest(c)!=m["config_sha256"]
                    or sha(path/"metrics.jsonl") != m["artifacts"]["metrics_sha256"]
                    or sha(path/m["artifacts"]["final_checkpoint"]) != m["artifacts"]["final_sha256"]):
                raise ValueError(f"Unverified run {path}")
            ident = dict(id=j.id,suite=name,group=j.group,phase=c["phase"],method=c["method"],
                         seed=c["seed_id"],dimension=c["dimension"],batch=c["batch"],target=c["minority_mass"])
            manifest_refs.append(ident | dict(config_sha256=m["config_sha256"],source=m["source"]["revision"],
                                 metrics_sha256=m["artifacts"]["metrics_sha256"],final_sha256=m["artifacts"]["final_sha256"],
                                 started=m["started_at"],finished=m["finished_at"],status=m["status"]))
            counter = hashlib.sha256()
            totals = np.zeros(8,dtype=np.int64)
            curve,diag = [],[]
            nsteps = 0
            for r in committed(path/"metrics.jsonl",m):
                if r["kind"]=="train":
                    nsteps += 1
                    assert nsteps==r["step"] and sum(r["real_counts"])==c["batch"]
                    counter.update(bytes(r["real_counts"]))
                    totals += r["real_counts"]
                    missing = r["missing_batch_fractions"]
                elif r["kind"]=="transport_probe":
                    for plan,v in r["plans"].items():
                        diag.append(ident | dict(step=r["step"],plan=plan) | v)
                elif r["kind"]=="evaluation":
                    ev = r
                    curve.append(ident | {k:r[k] for k in ("step","real_observations","training_seconds")}
                                 | measures(r,c["minority_mass"]))
            assert nsteps == c["steps"] == ev["step"] and ev["generated"]["n"] == c["final_samples"]
            curves.extend(curve)
            probes.extend(diag)
            g,ref = ev["generated"],ev["reference"]
            for k in (*range(8),"6+7"):
                indices = [6,7] if k=="6+7" else [k]
                p = sum(c["probabilities"][i] for i in indices)
                count = sum(g["counts"][i] for i in indices)
                accepted = sum(g["gated_counts"][i] for i in indices)
                rac = sum(ref["gated_counts"][i] for i in indices)
                lo,hi = wilson(count,g["n"])
                alo,ahi = wilson(accepted,g["n"])
                modes.append(ident | dict(mode=k,target_probability=p,count=count,total=g["n"],
                            mass=count/g["n"],raw_recovery=count/g["n"]/p,absolute_error=abs(count/g["n"]-p),
                            wilson_lo=lo,wilson_hi=hi,accepted_count=accepted,accepted_total=g["accepted"],
                            accepted_per_all=accepted/g["n"],accepted_wilson_lo=alo,accepted_wilson_hi=ahi,
                            reference_accepted_count=rac,reference_accepted_total=ref["accepted"],
                            gate_recovery=ratio(accepted/g["n"],rac/ref["n"]),
                            accepted_conditional=ratio(accepted,g["accepted"]),real_train_count=int(totals[indices].sum()),
                            within_sd_x=g["within"][k]["axis_sd"][0] if k!="6+7" and g["within"][k]["axis_sd"] else None,
                            within_sd_y=g["within"][k]["axis_sd"][1] if k!="6+7" and g["within"][k]["axis_sd"] else None,
                            center_bias=float(np.linalg.norm(g["within"][k]["center_offset"])) if k!="6+7" and g["within"][k]["count"] else None))
            spreads = [np.mean(w["axis_sd"]) for w in g["within"] if w["axis_sd"] is not None]
            biases = [np.linalg.norm(w["center_offset"]) for w in g["within"] if w["center_offset"] is not None]
            run = curve[-1] | dict(attempts=m["attempt"],within_sd=float(np.mean(spreads)),within_bias=float(np.mean(biases)),
                       nuisance_sd=mean(g["nuisance_sd"]) if c["dimension"]>2 else None,
                       nuisance_sd_mae=mean(abs(x-.35) for x in g["nuisance_sd"]) if c["dimension"]>2 else None,
                       nuisance_mean_mae=mean(abs(x) for x in g["nuisance_mean"]) if c["dimension"]>2 else None,
                       step_ms=1000*m["elapsed"]["training_seconds"]/nsteps,forward_samples_s=ev["inference_samples_per_second"],
                       forward_batch=ev["full_batch_size"],parameters=m["resources"]["parameters"],
                       reference_assignment_errors=ev["reference_assignment_errors"],
                       rss_mib=m["resources"]["process_high_water_rss_bytes"]/1024**2,
                       missing_6=missing[0],missing_7=missing[1],missing_both=missing[2],missing_any=missing[3],
                       expected_missing_one=(1-c["minority_mass"]/2)**c["batch"],
                       expected_missing_both=(1-c["minority_mass"])**c["batch"],
                       data_digest=counter.hexdigest(),reference_digest=digest(ref),**m["elapsed"])
            cp = torch.load(path/m["artifacts"]["final_checkpoint"],map_location="cpu",weights_only=True)
            if cp["run_id"]!=j.id or cp["config"]!=c or cp["step"]!=nsteps:
                raise ValueError("Final checkpoint is inconsistent with the run")
            for stream_name in ("data","query"):
                state = cp["task"]["streams"][stream_name].numpy().tobytes()
                run[stream_name+"_rng_sha256"] = hashlib.sha256(state).hexdigest()
            for which in ("cross","self"):
                for axis in ("row","col"):
                    run[f"{which}_{axis}_max"]=max((d[axis+"_l1"] for d in diag if d["plan"]==which),default=None)
            runs.append(run)
            if c["dimension"]>2:
                generated,reference = checkpoint_samples(cp,c,4096)
                for kind,samples,stats in (("generated",generated,g),("real",reference,ref)):
                    detail = covariance(samples)
                    nuisance.append(ident | dict(source=kind,covariance_n=4096,moments_n=stats["n"],
                                mean_absolute_offset=mean(abs(x) for x in stats["nuisance_mean"]),
                                mean_sd=mean(stats["nuisance_sd"]),sd_mae=mean(abs(x-.35) for x in stats["nuisance_sd"])) | detail)
            if c["phase"]!="production":
                continue
            if c["dimension"]==2 and c["batch"]==64 and c["minority_mass"] in (.25,.01) and c["seed_id"]==11:
                fake,real = checkpoint_samples(cp,c,2048,gallery=True)
                assert torch.allclose(fake[:c["gallery_size"]],torch.tensor(ev["gallery_xy"]),atol=2e-5)
                for kind,points in (("generated",fake),("reference",real)):
                    for index,(x,y) in enumerate(points.tolist()):
                        gallery.append(ident | dict(source=kind,index=index,x=x,y=y))
            periodic = [r for r in curve if r["n"]==c["periodic_samples"]]
            for seconds in TIME_BUDGETS:
                chosen = select(periodic,"training_seconds",seconds)
                if chosen:
                    budgets.append(chosen | dict(comparison="training_seconds",budget=seconds,available=True))
                else:
                    budgets.append(ident | dict(comparison="training_seconds",budget=seconds,available=False))
            if c["dimension"]==2 and c["minority_mass"] in (.25,.01):
                budgets.append(curve[-1] | dict(comparison="equal_updates",budget=c["steps"],available=True))
                if c["batch"]==64:
                    step = c["steps"]//2
                    file = out/"rescored"/f"{j.id}-{step}.json"
                    if not file.exists():
                        score(path.resolve(),step,file.resolve())
                    extra = read(file)
                    assert extra["run_id"]==j.id and sha(path/f"step-{step}.pt")==extra["checkpoint_sha256"]
                    point = ident | dict(step=step,real_observations=step*64,training_seconds=extra["training_seconds"])
                    point.update(measures(extra["metrics"],c["minority_mass"]))
                else:
                    point = curve[-1]
                budgets.append(point | dict(comparison="equal_observations",budget=point["real_observations"],available=True))
    prod = [r for r in runs if r["phase"]=="production"]
    pairs = paired_differences(prod)
    by_budget = defaultdict(list)
    for row in budgets:
        by_budget[tuple(row[k] for k in (*GROUP,"seed","comparison","budget"))].append(row)
    for pair in by_budget.values():
        shared = len(pair)==2 and all(r["available"] for r in pair)
        for row in pair:
            row["pair_supported"] = shared
    matched = [r for r in budgets if r["pair_supported"]]
    end = [r for r in prod if r["dimension"]==2 and r["target"] in (.25,.01)]
    lookup = {(r["seed"],r["method"],r["target"],r["batch"]):r for r in end}
    interaction = []
    for seed,method in sorted({(r["seed"],r["method"]) for r in end}):
        for metric in ("rejection","absolute_error","recovery","gate_recovery","gate_absolute_error","tv","sw1"):
            def change(target):
                return lookup[seed,method,target,32][metric]-lookup[seed,method,target,64][metric]
            interaction.append(dict(seed=seed,method=method,metric=metric,balanced_B32_minus_B64=change(.25),
                               severe_B32_minus_B64=change(.01),difference_of_changes=change(.01)-change(.25)))
    prod_modes = [r for r in modes if r["phase"]=="production"]
    for name,rows in [("runs",runs),("learning",curves),("modes",modes),("transport",probes),("nuisance",nuisance),
                      ("budgets",budgets),("budget-summary",group_summary(matched,(*GROUP,"method","comparison","budget"),
                       ("step","training_seconds","real_observations","tv","sw1","rejection","gate_recovery","recovery"))),
                      ("mode-summary",group_summary(prod_modes,(*GROUP,"method","mode"),
                       ("mass","raw_recovery","absolute_error","accepted_per_all","gate_recovery","accepted_conditional"))),
                      ("interaction",interaction),("interaction-summary",group_summary(interaction,("method","metric"),
                       ("balanced_B32_minus_B64","severe_B32_minus_B64","difference_of_changes"))),
                      ("gallery",gallery),("provenance",manifest_refs),("paired",pairs),
                      ("summary",group_summary(prod,(*GROUP,"method"),METRICS)),
                      ("paired-summary",group_summary(pairs,GROUP,METRICS))]:
        write_rows(out/(name+".csv"),rows)
    costs = {}
    for name in names:
        members = [r for r in runs if r["suite"]==name]
        dates = [p for p in manifest_refs if p["suite"]==name]
        costs[name] = dict(completed=len(members),attempts=sum(r["attempts"] for r in members),
                           first_started=min(p["started"] for p in dates),last_finished=max(p["finished"] for p in dates),
                           max_process_rss_mib=max(r["rss_mib"] for r in members),
                           **{k:sum(r[k] for r in members) for k in ("training_seconds","evaluation_seconds",
                                                                     "io_seconds","wall_seconds")})
    save(out/"analysis.json",dict(source_sha256=sha(Path(__file__)),suites=names,completed=len(runs),costs=costs,
         production_seeds=sorted({r["seed"] for r in prod}),time_budgets_seconds=TIME_BUDGETS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results/runs")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--suites",nargs="+",required=True)
    args=parser.parse_args()
    extract(args.root,args.out,args.suites)
