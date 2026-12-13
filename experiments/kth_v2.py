"""Matched V2 queue. Train uses validation; finish seals one paired checkpoint before official scoring."""
import argparse
import json
import math
import shutil
import signal
import zipfile
from pathlib import Path
from time import monotonic

import torch
from experiments.configuration import ROOT, STREAMS, Job, digest, read
from experiments.kth import parent_state, register, source_snapshot
from experiments import kth_recovery
from experiments.kth_kit import files as base_files
from experiments.registry import atomic, lock, observed_status, save, sha
from experiments.runner import execute
from experiments.v2_acquire import main as acquire_sources
from src.kth.data import CACHE, Clips, prepare
from src.kth.evaluation import gif, neighbors, rng
from src.kth.model import generate
from src.mnist.task import check_device
from src.visual_v2.evaluation import Evaluation, blind_sheet, latency
from src.visual_v2.resize import load_generator
from src.visual_v2.preparation import prepare_networks, store
from src.visual_v2.task import GeneratorTask, Geometry

ROOT_RUNS = ROOT/"results/runs/kth-v2"
ASSETS = ROOT/"results/runs/v2-assets"
EVIDENCE = ROOT/"results/m5-v2"
SETTINGS = ROOT/"configs/kth-v2.json"


def sources():
    snapshot = source_snapshot()
    files = list((ROOT/"src/visual_v2").glob("*.py"))
    files += [Path(__file__),ROOT/"experiments/kth.py",ROOT/"experiments/kth_recovery.py"]
    return dict(snapshot, **{str(p.relative_to(ROOT)):sha(p) for p in files})


def resolve(settings, profile, variant, budget, device, source, data_hash, records, geom, recover=False):
    prod = profile=="production"
    budgets = settings["budgets"] if prod else [settings["pilot_steps"]]
    if budget not in budgets:
        raise ValueError(f"Supported {profile} endpoints: {budgets}")
    parents = {}
    offset = 0
    seed = settings["production_seed" if prod else "pilot_seed"]
    for end in budgets:
        gap = end-offset
        retain = settings["retain_every"] if prod else max(1,end//2)
        for method in ("wflow","drifting"):
            c = dict(dataset="kth6-v2", version=settings["version"], phase=profile, method=method,
                     seed_id=seed,rng_seeds={s:int(digest([seed,s])[:15],16) for s in STREAMS},
                     size=64,frames=16,latent_dim=128, threads=2,precision="float32",device=device,
                     source_revision=digest(source),prepared_sha256=data_hash, representation=variant,
                     assets={k:v[0]["weights_sha256"] for k,v in records.items()}, group_scales=geom.scales,
                     weights=geom.weights, lr=settings["lr"],warmup=settings["warmup"],ema_decay=settings["ema_decay"],
                     epsilon_ratio=settings["epsilon_ratio"], iterations=settings["iterations"],batch=settings["batch" if prod else "pilot_batch"],
                     temperatures=[.02,.05,.2], steps=gap,target=end,offset=offset,parent=parents.get(method),
                     run_seconds=settings["stage_hours"]*3600 if prod else 600,
                     diagnose_every=settings["checkpoint_every"] if prod else 50,
                     checkpoint_every=settings["checkpoint_every"] if prod else 50,
                     evaluate_every=settings["gallery_every"] if prod else retain,
                     retained_steps=sorted(set(range(retain,gap+1,retain))|{gap}),
                     periodic_samples=96,final_samples=96,report_samples=240)
            if prod:
                c["sinkhorn_policy"] = settings["sinkhorn_policy"]
                if recover:
                    c["recovery_origin"] = kth_recovery.ORIGIN
            job = Job(c,profile,0,digest(c))
            parents[method] = job.id
            yield job
        if end==budget:
            return
        offset = end


def export(bundle, jobs, records, root, final, cache=None):
    dest = root/(bundle.name+("-test" if final else "-validation")+".zip")
    entries = {str(p.relative_to(bundle)):p for p in bundle.rglob("*") if p.is_file()}
    if not final:
        entries = {k:p for k,p in entries.items() if not k.startswith("test-")}
    for role,(_,folder) in records.items():
        for name in ("weights.pt","record.json"):
            entries[f"assets/{role}/{name}"] = folder/name
    for name in ("prepared.json","clips.json"):
        entries["dataset/"+name] = (cache or CACHE)/name
    for name in kit_files():
        entries["code/"+name] = ROOT/name
    for job in jobs:
        path = root/job.id
        m = read(path/"manifest.json")
        names = ["manifest.json","config.json","metrics.jsonl",*m["artifacts"]["retained"].values()]
        names.extend(p.name for p in path.glob("clips-*.gif"))
        if "recovery" in m["inputs"]:
            names.extend(("parent-config.json", "parent-manifest.json", "parent-uncommitted.jsonl"))
        if (path/"initial.json").exists():
            names.append("initial.json")
        for name in names:
            entries[job.id+"/"+name] = path/name
    size = sum(p.stat().st_size for p in entries.values())
    if shutil.disk_usage(root).free < size+128*1024**2:
        raise OSError("Free space required to write transfer ZIP: "+str(size+128*1024**2))
    def write(f):
        with zipfile.ZipFile(f,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name,p in sorted(entries.items()):
                z.write(p,name)
            z.writestr("sha256.json",json.dumps({k:sha(p) for k,p in entries.items()},indent=2))
    atomic(dest,write)
    print("TRANSFER",dest,"SHA-256",sha(dest),flush=True)
    return dest


def kit_files():
    extra = [p for p in (ROOT/"src/visual_v2").glob("*.py")]
    files = set(base_files())|{str(p.relative_to(ROOT)) for p in extra}
    return sorted(files|{"experiments/kth_v2.py","experiments/kth_recovery.py","experiments/v2_kit.py","experiments/v2_acquire.py","experiments/v2_bench.py","experiments/v2_capacity.py",
                         "configs/kth-v2.json","v2.sh","recover.sh","docs/v2.md","docs/kth-recovery.md","tests/test_visual_v2.py","tests/test_kth_recovery.py"})


def select(root,jobs):
    scores = {}
    for j in jobs:
        rows = [json.loads(line) for line in (root/j.id/"metrics.jsonl").read_text().splitlines()]
        for r in rows:
            if r["kind"]=="evaluation" and r["step"] in j.config["retained_steps"]:
                cp = root/j.id/f"step-{r['step']}.pt"
                scores.setdefault(r["global_step"],{})[j.config["method"]] = dict(
                    run=j.id,step=r["step"],score=r["selection_score"],sha256=sha(cp))
    pairs = [(sum(v["score"] for v in pair.values())/2,step) for step,pair in scores.items() if len(pair)==2]
    score,step = min(pairs)
    return dict(global_step=step, paired_mean_validation=score, selected=scores[step], candidates=scores)


def complete(root,jobs,records,data,scorer,profile,finish,cache=None):
    bundle = root/("pair-"+digest([j.id for j in jobs])[:16])
    bundle.mkdir(exist_ok=True)
    choice = select(root,jobs)
    marker = bundle/"validation-selection.json"
    if marker.exists() and read(marker)!=json.loads(json.dumps(choice)):
        raise ValueError("Selected weights differ from the previously recorded validation decision")
    save(marker,choice)
    if finish:
        # One official endpoint per study lineage, including later extensions.
        seal = root/("official-"+jobs[0].id[:16]+".json")
        freeze = dict(pair=bundle.name,global_step=choice["global_step"],selected=choice["selected"])
        if seal.exists() and read(seal)!=freeze:
            raise ValueError("An official test endpoint has already been frozen for this lineage")
        save(seal,freeze)
        save(bundle/"test-freeze.json",freeze)
    models = {}
    split = "test" if finish else "validation"
    by_id = {j.id:j for j in jobs}
    for method,selected in choice["selected"].items():
        cp_path = root/selected["run"]/f"step-{selected['step']}.pt"
        if sha(cp_path)!=selected["sha256"]:
            raise ValueError("Selected checkpoint checksum mismatch")
        cp = torch.load(cp_path,weights_only=True,map_location="cpu")
        c = by_id[selected["run"]].config
        if cp["config"]!=c or cp["run_id"]!=selected["run"] or cp["step"]!=selected["step"]:
            raise ValueError("Incompatible retained checkpoint")
        portable = bundle/(method+".pt")
        store(portable,dict(format="m5-v2-resize",ordinary=cp["task"]["model"],ema=cp["task"]["ema"],
                            config=c,global_step=choice["global_step"],source_checkpoint=selected["sha256"]))
        model = load_generator(portable,c["device"])
        models[method] = model
        gallery = generate(model,8,c["rng_seeds"]["gallery"])
        gif(bundle/(method+".gif"),gallery,2)
        metrics = scorer(model,c,split,c["report_samples"])
        save(bundle/f"{split}-{method}.json",dict(source=selected, metrics=metrics,
             nearest_training=neighbors(data,gallery[:4]), batch1_latency_s=latency(model,c["device"])))
    ids,_ = data.draw(split,6,rng(1931),balanced=True)
    blind_sheet(bundle/(split+"-blinded"), data.pixels(ids), models, c["rng_seeds"]["gallery"])
    save(bundle/(split+"-reference-ids.json"),ids.tolist())
    return export(bundle,jobs,records,root,finish,cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","pilot","bench","train","finish","export","status","check","verify-recovery"))
    parser.add_argument("--recover-kit", type=Path, help="Original failed kit on the training Mac")
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    parser.add_argument("--representation",choices=("handcrafted","groups"),default="groups")
    parser.add_argument("--budget",type=int)
    parser.add_argument("--profile",choices=("pilot","production"),default="production")
    args = parser.parse_args()
    cmd = args.command
    if cmd == "verify-recovery" and not args.recover_kit:
        parser.error("verify-recovery requires the original --recover-kit")
    if args.recover_kit and (cmd not in ("verify-recovery","train","export","finish","status")
                             or args.device != "mps" or args.profile != "production"):
        parser.error("Recovery requires the production MPS queue")
    if cmd=="status":
        for path in sorted(ROOT_RUNS.glob("*/manifest.json")):
            m = read(path)
            c = read(path.with_name("config.json"))
            print(c["phase"],c["representation"],c["method"], observed_status(ROOT_RUNS,m),
                  c["offset"]+m["completed_steps"],"/",c["target"],m.get("reason",""))
        return
    torch.set_num_threads(2)
    check_device(args.device)
    if cmd=="check":
        from experiments.registry import machine
        print(machine()[0]["hardware"],args.device,torch.__version__,flush=True)
        return
    if shutil.disk_usage(ROOT).free<8*1024**3:
        raise OSError("V2 needs at least 8 GiB free for caches, retained checkpoints and transfer")
    cfg = read(SETTINGS)
    cache = CACHE
    if args.recover_kit:
        if args.recover_kit.resolve() == ROOT.resolve():
            raise ValueError("Extract the repair kit alongside the original kit")
        cache, nets, records, origin = kth_recovery.inputs(args.recover_kit, ASSETS, args.device)
        data = Clips(64, cache)
        data_hash = sha(cache/"prepared.json")
    else:
        if not (CACHE/"prepared.json").exists():
            acquire_sources()
        prepare()
        data = Clips(64)
        data_hash = sha(CACHE/"prepared.json")
        nets, records = prepare_networks(data,ASSETS,cfg,args.device,data_hash)
    if cmd=="prepare":
        for k,(r,folder) in records.items():
            print(k,folder,r["validation"]["ordered"]["accuracy"])
        return
    geom = Geometry(data,nets["encoder"],args.representation,cfg["weights"],args.device)
    if args.recover_kit:
        frozen = read(origin/"config.json")["group_scales"]
        if geom.scales.keys() != frozen.keys() or any(
                not math.isclose(value, frozen[k], rel_tol=2e-5) for k,value in geom.scales.items()):
            raise ValueError("Recomputed feature calibration disagrees with the failed run")
        geom.scales = frozen
    if cmd=="bench":
        from experiments.v2_bench import bandwidth,benchmark
        with lock(ROOT_RUNS):
            folder = EVIDENCE/("bench-resize-"+args.device)
            folder.mkdir(exist_ok=True,parents=True)
            bandwidth(data,geom,args.device,folder)
            benchmark(data,geom,cfg,args.device,folder)
        return
    profile = "pilot" if cmd=="pilot" else args.profile if cmd=="export" else "production"
    if profile=="production" and args.representation!="groups":
        raise ValueError("The production protocol uses learned groups")
    budget = args.budget or (cfg["pilot_steps"] if profile=="pilot" else cfg["budgets"][0])
    source = sources()
    jobs = list(resolve(cfg,profile,args.representation,budget,args.device,source,data_hash,records,geom,
                        recover=bool(args.recover_kit)))
    if cmd == "verify-recovery":
        kth_recovery.inspect_parent(origin, jobs[0].config)
        print("Verified original environment, dataset, assets, failed log and step-3000 checkpoint. "
              "First W-Flow update: 3001. First Drifting update: 1.", flush=True)
        return
    stop = []
    def interrupted(sig,frame):
        stop.append(("interrupted",signal.Signals(sig).name))
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,interrupted)
    with lock(ROOT_RUNS):
        if cmd in ("export","finish") and any(not (ROOT_RUNS/j.id/"manifest.json").exists() for j in jobs):
            raise ValueError("No complete queue for that budget, device and profile")
        manifests = [kth_recovery.fork(ROOT_RUNS,j,source,origin) if args.recover_kit and j == jobs[0]
                     else register(ROOT_RUNS,j,source) for j in jobs]
        evaluator = Evaluation(data,nets["evaluator"],args.device)
        allowance = cfg["max_queue_hours"]*3600-sum(m["elapsed"]["wall_seconds"] for m in manifests)
        deadline = monotonic()+allowance
        def reason(step):
            if stop:
                return stop[0]
            if monotonic()>=deadline:
                return ("interrupted","24-hour cumulative queue allowance exhausted")
        for j,m in zip(jobs,manifests):
            if cmd in ("export","finish") and m["status"]!="completed":
                raise ValueError("Selected queue is incomplete")
            path = ROOT_RUNS/j.id
            def factory(c):
                task = GeneratorTask(c,data,geom,evaluator,path,parent_state(ROOT_RUNS,c))
                if not c["offset"] and not (path/"clips-000000.gif").exists():
                    gif(path/"clips-000000.gif",generate(task.model,8,c["rng_seeds"]["gallery"]),2)
                    save(path/"initial.json",evaluator(task.model,c,"validation",96))
                return task
            print(j.config["phase"],j.config["method"],j.config["representation"],j.config["target"],j.id,flush=True)
            status = execute(ROOT_RUNS,j,m,reason,1,factory)
            if status!="completed":
                raise RuntimeError(f"{status} after {m['completed_steps']} steps: {m.get('error',m.get('reason'))}")
        complete(ROOT_RUNS,jobs,records,data,evaluator,profile,cmd=="finish",cache)


if __name__=="__main__":
    main()
