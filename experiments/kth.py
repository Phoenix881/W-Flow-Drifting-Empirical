"""Standalone serial KTH six-action queue. Each extension inherits a committed checkpoint."""
import argparse
import json
import shutil
import signal
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg
import torch

from experiments.configuration import ROOT,STREAMS,Job,digest,read,source_files
from experiments.evaluation import sync
from experiments.registry import atomic,compatible_environment,environment,lock,machine,observed_status,save,sha
from experiments.runner import execute
from experiments.kth_kit import files as kit_files
from src.mnist.task import check_device
from src.kth.data import ACTIONS,CACHE,Clips,prepare
from src.kth.evaluation import Reader,gif,neighbors,rng
from src.kth.model import generate,load_generator
from src.kth.task import VideoTask,calibrate

RUNS = ROOT/"results/runs/kth"
CONFIG = ROOT/"configs/kth.json"


def source_snapshot():
    names = set(source_files())
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/kth").glob("*.py"))
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/mnist").glob("*.py"))
    names.update(("experiments/kth.py","configs/kth-requirements.txt"))
    return {k:sha(ROOT/k) for k in sorted(names)}


def resolve(settings,profile,device,variant,assets,scale,source,budget):
    p = settings[profile]
    targets = [p["steps"]] if profile!="production" else p["budgets"]
    if ((p["size"],p["frames"]) not in ((32,8),(64,16)) or settings["batch"]<2
            or settings["latent"]!=64 or settings["lr"]<=0 or settings["epsilon_ratio"]<=0
            or settings["iterations"]<1 or min(p["gallery"],p["checkpoint"],p["wall_seconds"])<1
            or targets!=sorted(set(targets)) or targets[0]<=10
            or any(settings[k]<12 or settings[k]%6 for k in ("validation_samples","report_samples"))):
        raise ValueError("Invalid KTH shape, budget, optimizer or balanced evaluation settings")
    if budget is None:
        budget = targets[0]
    if budget not in targets:
        raise ValueError(f"Choose a {profile} budget from {targets}")
    parents = {}
    offset = 0
    for target in targets:
        steps = target-offset
        for method in ("wflow","drifting"):
            c = dict(dataset="kth6",actions=list(ACTIONS),method=method,phase=profile,
                     seed_id=p["seed"],rng_seeds={k:int(digest([p["seed"],k])[:15],16) for k in STREAMS},
                     size=p["size"],frames=p["frames"],latent_dim=64,batch=settings["batch"],lr=settings["lr"],
                     representation=variant,calibration_median=scale,precision="float32",threads=2,
                     device=device,steps=steps,offset=offset,target=target,parent=parents.get(method),
                     prepared_sha256=digest(assets),source_revision=digest(source),
                     run_seconds=p["wall_seconds"],evaluate_every=p["gallery"],diagnose_every=p["checkpoint"],
                     checkpoint_every=p["checkpoint"],periodic_samples=settings["validation_samples"],
                     final_samples=settings["validation_samples"],report_samples=settings["report_samples"],
                     retained_steps=sorted(set(range(p["gallery"],steps+1,p["gallery"]))|{steps}),
                     objective=(dict(epsilon=scale*settings["epsilon_ratio"],iterations=settings["iterations"],eta=1.)
                                if method=="wflow" else dict(temperatures=settings["temperatures"])))
            job = Job(c,profile,0,digest(c))
            parents[method] = job.id
            yield job
        offset = target
        if target==budget:
            break


def register(root,j,source):
    path = root/j.id
    path.mkdir(exist_ok=True)
    c = j.config
    manifest = path/"manifest.json"
    if manifest.exists():
        m = read(manifest)
        if read(path/"config.json")!=c or m["config_sha256"]!=digest(c) or m["source"]["files"]!=source:
            raise ValueError("Run manifest incompatible with resolved KTH config")
        return m
    if any(p.name!="config.json" for p in path.iterdir()):
        raise ValueError(f"Missing manifest in existing run {path}")
    save(path/"config.json",c)
    m = dict(schema_version=2,run_id=j.id,phase=c["phase"],status="pending",attempt=0,history=[],
             completed_steps=0,committed_bytes=0,config_sha256=digest(c),seed_id=c["seed_id"],
             rng_seeds=c["rng_seeds"],source=dict(files=source,revision=digest(source),git_base=machine()[1]),
             environment=environment(c),inputs=dict(prepared=c["prepared_sha256"],parent=c["parent"]),
             artifacts=dict(resolved_config="config.json",metrics="metrics.jsonl"),
             elapsed=dict(training_seconds=0.,evaluation_seconds=0.,io_seconds=0.,wall_seconds=0.))
    save(manifest,m)
    return m


def parent_state(root,c):
    if not c["parent"]:
        return None
    folder = root/c["parent"]
    m = read(folder/"manifest.json")
    cp = folder/m["artifacts"]["final_checkpoint"]
    if m["status"]!="completed" or sha(cp)!=m["artifacts"]["final_sha256"]:
        raise ValueError("Incomplete or damaged parent checkpoint")
    state = torch.load(cp,map_location="cpu",weights_only=True)
    if (state["run_id"]!=c["parent"] or state["config"]["target"]!=c["offset"] or
            state["step"]!=state["config"]["steps"] or not compatible_environment(state["environment"],environment(c))):
        raise ValueError("Incompatible extension checkpoint")
    return state


@torch.inference_mode()
def inference_cost(model,device):
    result = []
    for n in (1,8):
        z = torch.zeros(n,64,device=device)
        times = []
        for i in range(13):
            sync(device)
            start = perf_counter()
            model(z)
            sync(device)
            if i>=3:
                times.append(perf_counter()-start)
        result.append(dict(batch=n,median_s=statistics.median(times),min_s=min(times),max_s=max(times),
                           clips_per_second=n/statistics.median(times)))
    return result


def finalize(root,j,m,data,reader,split):
    path,c = root/j.id,j.config
    cp = path/m["artifacts"]["final_checkpoint"]
    marker = path/f"report-{split}.json"
    checksum = sha(cp)
    if checksum!=m["artifacts"]["final_sha256"]:
        raise ValueError("Final checkpoint digest mismatch")
    if marker.exists():
        old = read(marker)
        if old["checkpoint"]!=checksum or any(sha(path/k)!=h for k,h in old["files"].items()):
            raise ValueError("Damaged KTH report")
        return old
    start = perf_counter()
    model = load_generator(cp,c["device"])
    score = reader.score(model,c,split,c["report_samples"])
    clips = generate(model,8,c["rng_seeds"]["gallery"])
    name = f"clips-{c['target']:06d}.gif"
    gif(path/name,clips,32//c["frames"])
    atomic(path/"generator.pt",lambda f:torch.save(dict(format="kth6-generator-v1",config=c,run_id=j.id,
           weights={k:v.cpu() for k,v in model.state_dict().items()}),f))
    check = load_generator(path/"generator.pt",c["device"])
    torch.testing.assert_close(generate(check,8,c["rng_seeds"]["gallery"]),clips)
    nn = neighbors(data,clips[:4])
    updates,probes = [],[]
    for line in (path/"metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["kind"]=="train" and row["step"]>10:
            updates.append(row["update_seconds"])
        elif row["kind"]=="transport_probe":
            probes.extend(v for r in row["plans"].values() for v in r)
    windows = [statistics.mean(updates[len(updates)*i//3:len(updates)*(i+1)//3]) for i in range(3)]
    out = dict(run_id=j.id,checkpoint=checksum,metrics=score,neighbors=nn,update_seconds_windows=windows,
               max_marginal_l1=max(probes,default=None),inference=inference_cost(model,c["device"]),
               elapsed=m["elapsed"],resources=m["resources"],postprocess_s=perf_counter()-start,
               files={k:sha(path/k) for k in ("generator.pt",name)})
    save(marker,out)
    return out


def preview(data,folder):
    """Local-only validation gallery: action rows, scenario columns, deterministic IDs."""
    ids = [next(i for i,r in enumerate(data.meta) if r["split"]=="validation" and
                r["action"]==a and r["scenario"]==s) for a in range(6) for s in range(1,5)]
    x = data.pixels(ids)
    gif(folder/f"real-{data.size}.gif",x,4 if data.size==32 else 2)
    save(folder/f"real-{data.size}.json", [data.meta[i] for i in ids])


def comparison(root,selected):
    curves = {"wflow":[],"drifting":[]}
    for j in selected:
        curve = curves[j.config["method"]]
        previous = curve[-1]["cumulative_wall_s"] if curve else 0.
        for line in (root/j.id/"metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["kind"]=="train":
                wall = previous+row["active_wall_seconds"]
            if row["kind"]=="evaluation":
                curve.append(dict(global_step=row["global_step"],cumulative_wall_s=wall,n=row["n"],
                                  split=row["split"],descriptor_sliced_w1=row["descriptor_sliced_w1"],
                                  mean_motion=row["generated"]["mean"][2]))
    cap = min(rows[-1]["cumulative_wall_s"] for rows in curves.values())
    common = {k:next((v for v in reversed(rows) if v["cumulative_wall_s"]<=cap),None)
              for k,rows in curves.items()}
    return dict(validation=curves,common_wall_s=cap,under_common_budget=common)


def export(root,selected,reader):
    dest = root/("kth-"+digest([j.id for j in selected])[:16]+".zip")
    entries = {"dataset/"+k:CACHE/k for k in ("prepared.json","clips.json")}
    evaluator = root/("reader-"+selected[0].id[:16]+".pt")
    atomic(evaluator,lambda f:torch.save(dict(mean=reader.mean,std=reader.std,bank=reader.bank,
           labels=reader.labels,validation=reader.validation,motion_floor=reader.floor,
           acceleration_ceiling=reader.ceiling,prepared=selected[0].config["prepared_sha256"]),f))
    entries["evaluator.pt"] = evaluator
    for name in kit_files():
        entries["code/"+name] = ROOT/name
    for j in selected:
        folder = root/j.id
        m = read(folder/"manifest.json")
        names = {"manifest.json","config.json","metrics.jsonl","generator.pt",*m["artifacts"]["retained"].values()}
        names.update(p.name for pattern in ("clips-*.gif","report-*.json") for p in folder.glob(pattern))
        for name in names:
            entries[j.id+"/"+name] = folder/name
    summary = dest.with_suffix(".json")
    save(summary,comparison(root,selected))
    entries["comparison.json"] = summary
    def write(f):
        with zipfile.ZipFile(f,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name,p in entries.items():
                z.write(p,name)
            z.writestr("sha256.json",json.dumps({k:sha(p) for k,p in entries.items()},indent=2))
    atomic(dest,write)
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise ValueError("Export CRC mismatch")
    print(f"TRANSFER {dest}  SHA-256 {sha(dest)}",flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("check","prepare","plan","pilot","benchmark","train","status","evaluate","export"))
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    parser.add_argument("--profile",choices=("pilot","benchmark","production"),default="production")
    parser.add_argument("--budget",type=int)
    parser.add_argument("--representation",choices=("pixels","pixels-motion","foreground-motion"),default="foreground-motion")
    args = parser.parse_args()
    cmd = args.command
    if cmd=="status":
        for p in sorted(RUNS.glob("*/manifest.json")):
            m,c = read(p),read(p.with_name("config.json"))
            print(c["phase"],c["method"],c["device"],observed_status(RUNS,m),c["offset"]+m["completed_steps"],
                  "/",c["target"],m.get("reason",""),p.parent.name[:12])
        return
    if cmd=="check":
        check_device(args.device)
        print(machine()[0]["hardware"],"PyTorch",torch.__version__,"FFmpeg",imageio_ffmpeg.get_ffmpeg_version())
        subprocess.run([sys.executable,str(ROOT/"experiments/check_environment.py"),"--device",args.device],check=True)
        return
    if cmd!="prepare":
        check_device(args.device)
    assets = prepare()
    print("KTH clips by split and action:",assets["counts"],flush=True)
    if cmd=="prepare":
        for size in (32,64):
            preview(Clips(size),CACHE)
        return
    if shutil.disk_usage(ROOT).free<1536*1024**2:
        raise OSError("KTH queue needs 1.5 GiB free for checkpoints and export")
    profile = {"pilot":"pilot","benchmark":"benchmark","train":"production"}.get(cmd,args.profile)
    settings = read(CONFIG)
    torch.set_num_threads(2)
    data = Clips(settings[profile]["size"])
    scale = calibrate(data,args.representation)
    source = source_snapshot()
    jobs = list(resolve(settings,profile,args.device,args.representation,assets,scale,source,args.budget))
    for j in jobs:
        print(j.config["phase"],j.config["method"],j.config["offset"],"→",j.config["target"],j.id,flush=True)
    if cmd=="plan":
        return
    stop = []
    def request_stop(sig,frame):
        stop.append(("interrupted",signal.Signals(sig).name))
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,request_stop)
    with lock(RUNS):
        if cmd in ("evaluate","export") and any(not (RUNS/j.id/"manifest.json").exists() for j in jobs):
            raise ValueError("Missing selected jobs; use the same profile, budget, backend and representation")
        manifests = [register(RUNS,j,source) for j in jobs]
        reader = Reader(data)
        for j,m in zip(jobs,manifests):
            c = j.config
            if cmd in ("evaluate","export") and m["status"]!="completed":
                raise RuntimeError("Selected job is incomplete")
            def factory(config):
                return VideoTask(config,data,reader,RUNS/j.id,parent_state(RUNS,config))
            result = execute(RUNS,j,m,lambda step:stop[0] if stop else None,1,factory)
            if result!="completed":
                raise RuntimeError(f"{result} at {m['completed_steps']}: {m.get('reason')}")
            split = "test" if profile=="production" and c["target"]==jobs[-1].config["target"] else "validation"
            finalize(RUNS,j,m,data,reader,split)
            if stop:
                raise InterruptedError("Stopped at checkpoint; rerun the same command")
        export(RUNS,jobs,reader)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,OSError,subprocess.CalledProcessError) as error:
        sys.exit(str(error))
