"""Local matched continuation of the four audited full training states."""
import argparse
import math
import shutil
import signal
import sys
from pathlib import Path
from time import monotonic

import torch

from experiments.configuration import ROOT, Job, digest, read
from experiments.kth import register
from experiments.local_inputs import Assets, METHODS, Parents
from experiments.registry import compatible_environment, environment, lock, now, observed_status, save, sha
from experiments.runner import execute, restore
from src.mnist.task import check_device

RUNS = ROOT / "results/runs/local"
BUDGETS = {"video": (110000,125000,150000,175000,200000), "image": (30000,50000,100000)}
BASE = {"video": 100000, "image": 20000}
WALL_HOURS = 24
QUANTUM = 250
RETAIN = 5000


def resolve(parents, device):
    original = parents.manifests["wflow"]["source"]["files"]
    source = dict(original)
    for name in ("local_inputs", "local_training", "local_review"):
        key = f"experiments/{name}.py"
        source[key] = sha(ROOT / key)
    jobs = {}
    for method in METHODS:
        state = parents.states[method]
        base = parents.base
        end = BUDGETS[parents.kind][-1]
        c = dict(state["config"], device=device, offset=base, target=end, steps=end-base,
                 parent=state["run_id"], source_revision=digest(source), run_seconds=WALL_HOURS*3600,
                 retained_steps=list(range(RETAIN,end-base+1,RETAIN)),
                 migration=dict(lineage="local-continuation-v1", parent_sha256=parents.hashes[method],
                                source_revision=state["config"]["source_revision"],
                                original_environment=state["environment"], wall_hours_per_pair=WALL_HOURS,
                                scheduler="global-update warmup and EMA", writer_quantum=QUANTUM))
        jobs[method] = Job(c,c["phase"],0,digest(c))
    return source, jobs


def open_lineage(path, jobs, source, create):
    identity = {k:j.id for k,j in jobs.items()}
    marker = path / "lineage.json"
    actual = environment(jobs["wflow"].config)
    if marker.exists():
        previous = read(marker)
        if previous["runs"] != identity or not compatible_environment(previous["environment"],actual):
            raise ValueError("Local lineage source, settings, parent or environment changed. Preserve this registry for review.")
    elif any(path.glob("*/manifest.json")):
        raise ValueError("Existing run manifests are missing their local lineage record")
    elif create:
        path.mkdir(parents=True,exist_ok=True)
        save(marker,dict(runs=identity, environment=actual, created=now(),
                         parents={k:dict(run=j.config["parent"], **j.config["migration"]) for k,j in jobs.items()},
                         portability="Changing hardware can change the numerical trajectory."))
    if create:
        return {k:register(path,j,source) for k,j in jobs.items()}
    return {k:read(path/j.id/"manifest.json") for k,j in jobs.items() if (path/j.id/"manifest.json").is_file()}


def status(kind, device, path, target=None):
    counts, wall = {}, 0.
    record = read(ROOT/"models/catalog.json")[kind]
    if kind=="video":
        files = [ROOT/record["bundle"]/v["path"] for v in record["full"].values()]
    else:
        files = [ROOT/record["archive"], ROOT/record["encoder"]]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        print("Missing parent assets: "+", ".join(missing),flush=True)
    if (path.parent/"official.json").exists():
        seal = read(path.parent/"official.json")
        print(f"{kind} official endpoint sealed at budget {seal['budget']:,}, selected {seal['global_step']:,}")
    base = BASE[kind]
    target = target or (read(path/"target.json")["budget"] if (path/"target.json").exists() else BUDGETS[kind][0])
    ids = read(path/"lineage.json")["runs"] if (path/"lineage.json").exists() else {}
    remaining = 0.
    measured = True
    for method in METHODS:
        file = path/ids.get(method,"missing")/"manifest.json"
        m = read(file) if file.is_file() else {}
        step = m.get("completed_steps",0)
        counts[method] = base+step
        elapsed = m.get("elapsed",{}).get("wall_seconds",0.)
        wall += elapsed
        rate = elapsed/step if step else None
        if rate is None:
            measured = False
            rate = ({"video":(.3522,.2335), "image":(.083,.0266)}[kind][METHODS.index(method)] if device=="mps" else None)
        if rate is not None:
            remaining += max(0,target-counts[method])*rate
        state = observed_status(path,m) if m else ("parent missing" if missing else "parent ready")
        print(f"{kind} {device} {method:8} {counts[method]:,} updates | {state} | local wall {elapsed/60:.1f} min",flush=True)
    print(f"Target {target:,} each | current gap {abs(counts['wflow']-counts['drifting']):,} | "
          f"local runner wall {wall/3600:.2f}/{WALL_HOURS} h", flush=True)
    if measured or device=="mps":
        basis = "recorded local wall" if measured else "M4 planning rates"
        print(f"Estimated remaining {remaining/3600:.2f} h ({basis}, plus review and session preparation).",flush=True)
    return counts


def train(path, jobs, manifests, assets, target, deadline, signals, quantum=QUANTUM):
    base = assets.parents.base
    active = sum(m["elapsed"]["wall_seconds"] for m in manifests.values())
    wall_deadline = monotonic() + WALL_HOURS*3600 - active
    while min(m["completed_steps"] for m in manifests.values()) < target-base:
        if signals or monotonic() >= min(deadline,wall_deadline):
            break
        method = min(METHODS,key=lambda k:manifests[k]["completed_steps"])
        j, m = jobs[method], manifests[method]
        boundary = min(target-base,(m["completed_steps"]//quantum+1)*quantum)
        def reason(step):
            if signals or monotonic() >= deadline:
                return ("interrupted","Operator or session time limit")
            if monotonic() >= wall_deadline:
                return ("interrupted","Local paired wall allowance exhausted")
            if step >= boundary:
                return ("interrupted","Matched queue rotation")
        result = execute(path,j,m,reason,1,lambda c:assets.task(c,path/j.id))
        if result not in ("completed","interrupted"):
            raise ValueError(f"{method} {result}: {m.get('reason')}")
        print(f"{method} saved at {base+m['completed_steps']:,} | {m.get('reason',result)}",flush=True)
    if monotonic() >= wall_deadline:
        print("The separate local 24-hour generator allowance has been reached.",flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    for command in ("image","video","status","evaluate","export","finalize","publish"):
        q = sub.add_parser(command)
        if command in ("evaluate","export","finalize","publish"):
            q.add_argument("kind",choices=BUDGETS)
        q.add_argument("--device",choices=("mps","cpu"),default="mps")
        if command != "status":
            q.add_argument("--budget",type=int,required=command in ("image","video","finalize"))
        if command in BUDGETS:
            q.add_argument("--hours",type=float,help="Gracefully pause this invocation at an update boundary")
            q.add_argument("--dry-run",action="store_true",help="Check full state, assets and settings without writing")
    return p


def main(argv=None):
    from experiments.local_review import review, transfer, shared_budget
    p = parser()
    args = p.parse_args(argv)
    cmd = args.command
    if cmd == "status":
        for k in BUDGETS:
            status(k,args.device,RUNS/k/args.device)
        return
    kind = cmd if cmd in BUDGETS else args.kind
    if cmd in BUDGETS and args.budget not in (*BUDGETS[kind], BASE[kind]):
        p.error(f"Supported {kind} cumulative targets: {BASE[kind]}, {BUDGETS[kind]}")
    if args.budget is not None and (args.budget < BASE[kind] or args.budget > BUDGETS[kind][-1] or args.budget % RETAIN):
        p.error("Review a retained checkpoint at a multiple of 5,000 within this lineage")
    hours = getattr(args,"hours",None)
    if hours is not None and (not math.isfinite(hours) or hours<=0):
        p.error("--hours must be positive and finite")
    deadline = monotonic()+hours*3600 if hours is not None else math.inf
    signals = []
    if cmd in BUDGETS:
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda signum,_:signals.append(signum))
    torch.set_num_threads(2)
    check_device(args.device)
    if shutil.disk_usage(ROOT).free < 4*1024**3:
        raise OSError("Local continuation needs 4 GiB free for retained states and exports")
    path = RUNS/kind/args.device
    parents = Parents(kind)
    source, jobs = resolve(parents,args.device)
    if getattr(args,"dry_run",False):
        manifests = open_lineage(path,jobs,source,False)
        assets = Assets(parents,args.device)
        for method,j in jobs.items():
            task = assets.task(j.config,path)
            if any(float(v["step"]) != parents.base for v in task.opt.state.values()):
                raise ValueError("Restored optimizer update differs from parent")
            if method in manifests and manifests[method]["status"] != "pending":
                cp = restore(path/j.id,j,manifests[method],task)
                print(f"Verified local resume at {parents.base+cp['step']:,}")
            print(f"Verified {method} parent at {parents.base:,}, SHA-256 {parents.hashes[method]}")
        status(kind,args.device,path,args.budget)
        return
    with lock(RUNS), lock(path):
        manifests = open_lineage(path,jobs,source,True)
        if cmd in BUDGETS:
            if (path.parent/"official.json").exists():
                raise ValueError("This local lineage has an official endpoint and is closed to training")
            save(path/"target.json",dict(budget=args.budget))
            assets = Assets(parents,args.device)
            train(path,jobs,manifests,assets,args.budget,deadline,signals)
            counts = status(kind,args.device,path,args.budget)
            if min(counts.values()) >= args.budget:
                print("Matched target is available for review. Run ./train.sh evaluate",kind,flush=True)
            return
        bound = shared_budget(parents,manifests)
        budget = args.budget if args.budget is not None else bound
        if budget > bound:
            raise ValueError(f"Only {bound:,} updates have retained checkpoints for both methods")
        split = "test" if cmd=="finalize" else "validation"
        folder = review(path,parents,manifests,budget,split,args.device)
        print(folder,flush=True)
        if cmd in ("finalize","export","publish"):
            transfer(folder,path,parents,manifests,budget,cmd=="publish")


if __name__ == "__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError,KeyError,StopIteration) as exc:
        sys.exit(f"Local training stopped: {exc}")
