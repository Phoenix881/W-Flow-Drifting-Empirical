"""Standalone serial MNIST queue using the existing transaction and restart machinery."""
import argparse
import json
import platform
import shutil
import signal
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageDraw

from experiments.configuration import ROOT, STREAMS, Job, digest, read, source_files
from experiments.registry import atomic, environment, lock, machine, observed_status, save, sha
from experiments.runner import execute
from src.mnist.comparison import compare
from src.mnist.data import CACHE, classify, load_parts, prepare, verify
from src.mnist.evaluation import evaluate
from src.mnist.inference import generate, load_generator, timing
from src.mnist.models import DigitReader
from src.mnist.task import MnistTask, check_device

RUNS = ROOT/"results/runs/mnist"
SETTINGS = ROOT/"configs/mnist.json"


def sources():
    files = [*sorted((ROOT/"src/mnist").glob("*.py")), Path(__file__).resolve()]
    return {**source_files(), **{str(p.relative_to(ROOT)):sha(p) for p in files}}


def jobs(device, phase, assets):
    raw = read(SETTINGS)
    settings = raw.pop(phase)
    for group in ("pilot","production"):
        raw.pop(group,None)
    eps = raw.pop("epsilon_scale") * assets["calibration_median_half_squared"]
    iterations, temperatures = raw.pop("iterations"), raw.pop("temperatures")
    if (raw["prior"] != [.1]*10 or raw["batch"] < 2 or min(settings.values()) <= 0 or
            any(raw.get(k,settings.get(k)) % 10 for k in ("final_samples","periodic_samples"))):
        raise ValueError("Invalid balanced MNIST queue settings")
    # Keep the validation learning curve at one sample count, including its final point.
    settings["report_samples"] = settings["final_samples"]
    settings["final_samples"] = raw["periodic_samples"]
    files = sources()
    for method in ("wflow","drifting"):
        c = dict(**settings,**raw, method=method,device=device,phase=phase,
                 assets_sha256=digest(assets),retained_steps=[settings["steps"]//2, settings["steps"]],
                 rng_seeds={k:int(digest([settings["seed_id"],k])[:15],16) for k in STREAMS},
                 objective=(dict(epsilon=eps,iterations=iterations,eta=1.) if method=="wflow"
                            else dict(temperatures=temperatures)))
        yield Job(c,phase,0,digest([c,digest(files)]))


def register(root, job):
    # Keep the M2 synthetic manifest and its frozen source fingerprint intact.
    path = root/job.id
    path.mkdir(exist_ok=True)
    config, manifest = path/"config.json", path/"manifest.json"
    c = job.config
    files = sources()
    if manifest.exists():
        m = read(manifest)
        if (read(config) != c or m["source"]["files"] != files or m["config_sha256"] != digest(c)
                or m["run_id"] != job.id):
            raise ValueError(f"Incompatible MNIST registry at {path}")
        return m
    if any(p != config for p in path.iterdir()):
        raise ValueError(f"Existing artifacts without manifest at {path}")
    save(config,c)
    m = dict(schema_version=2,run_id=job.id,config_sha256=digest(c),phase=c["phase"],status="pending",
             attempt=0,history=[],completed_steps=0,committed_bytes=0,seed_id=c["seed_id"],rng_seeds=c["rng_seeds"],
             source=dict(files=files,revision=digest(files),git_base=machine()[1]),environment=environment(c),
             inputs=dict(dataset_version="mnist-idx-split4226-v1", representation_version=c["representation"],
                         evaluation_protocol="mnist-reader-frechet-v1",assets_sha256=c["assets_sha256"]),
             artifacts=dict(resolved_config="config.json",metrics="metrics.jsonl"),
             elapsed=dict(training_seconds=0.,evaluation_seconds=0.,io_seconds=0.,wall_seconds=0.))
    save(manifest,m)
    return m


def hardware(device):
    check_device(device)
    free = shutil.disk_usage(ROOT).free
    if free < 1024**3:
        raise OSError("MNIST needs at least 1 GiB of free working disk after setup")
    memory = None
    if platform.system()=="Darwin":
        proc = subprocess.run(["sysctl","-n","hw.memsize"],capture_output=True,text=True)
        if proc.returncode==0:
            memory = int(proc.stdout)
    if memory and memory < 4*1024**3:
        raise MemoryError("Less than 4 GiB physical memory for this visual queue")
    print(json.dumps(dict(device=device,hardware=machine()[0]["hardware"],physical_bytes=memory,
                          free_disk_bytes=free,torch=str(torch.__version__))),flush=True)


def gallery(images):
    tiles = images[:64,0].mul(255).round().byte().numpy().reshape(8,8,28,28)
    return Image.fromarray(tiles.transpose(0,2,1,3).reshape(224,224)).resize((448,448),Image.Resampling.NEAREST)


def training_windows(path):
    rows = [json.loads(line) for line in (path/"metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["kind"]=="train"]
    # Discard the first ten synchronized updates, then split into three contiguous windows.
    edges = [10 + (len(train)-10)*i//3 for i in range(4)]
    return [(train[b-1]["training_seconds"]-train[a-1]["training_seconds"])/(b-a)
            for a,b in zip(edges,edges[1:]) if b>a and a>0]


def report(path, job, manifest):
    c = job.config
    final = path/manifest["artifacts"]["final_checkpoint"]
    if sha(final) != manifest["artifacts"]["final_sha256"]:
        raise ValueError("Final checkpoint differs from the committed digest")
    marker = path/"report.json"
    if marker.exists():
        record = read(marker)
        if (record["checkpoint_sha256"] != sha(final) or
                any(sha(path/k)!=v for k,v in record["files"].items())):
            raise ValueError(f"Damaged MNIST report at {path}")
        return record
    start = perf_counter()
    model = load_generator(final,c["device"])
    reader = DigitReader().eval()
    reader.load_state_dict(torch.load(CACHE/"reader.pt", weights_only=True))
    split = "test" if c["phase"]=="production" else "validation"
    part = load_parts(CACHE,(split,))[split]
    metrics = evaluate(model,reader,part,c,c["report_samples"],split)
    samples = generate(model,64,c["rng_seeds"]["gallery"])
    atomic(path/"gallery.png",lambda f:gallery(samples).save(f,"PNG"))
    atomic(path/"generator.pt",lambda f:torch.save(dict(format="mnist-generator-v1",run_id=job.id,
           config=c,weights={k:v.cpu() for k,v in model.state_dict().items()}),f))
    portable = load_generator(path/"generator.pt",c["device"])
    torch.testing.assert_close(generate(portable,64,c["rng_seeds"]["gallery"]),samples)
    out = dict(run_id=job.id,checkpoint_sha256=sha(final),result=metrics,reader=classify(reader,part),
               inference=timing(model,c["device"]),training_seconds_per_update_windows=training_windows(path),
               resources=manifest["resources"],elapsed=manifest["elapsed"],postprocess_seconds=perf_counter()-start,
               files={k:sha(path/k) for k in ("gallery.png","generator.pt")})
    save(marker,out)
    return out


def pair_figure(root, selected):
    reports = [read(root/j.id/"report.json") for j in selected]
    canvas = Image.new("RGB",(920,500),"white")
    draw = ImageDraw.Draw(canvas)
    for i,(job,r) in enumerate(zip(selected,reports)):
        with Image.open(root/job.id/"gallery.png") as im:
            canvas.paste(im,(8+i*456,40))
        draw.text((8+i*456,12), f"{job.config['method']} | {job.config['steps']} updates | {r['result']['split']}",fill="black")
    path = root/("pair-"+digest([j.id for j in selected])[:16]+".png")
    atomic(path,lambda f:canvas.save(f,"PNG"))
    return path


def export(root, selected, figure, comparison, destination):
    files = {"prepared.json":CACHE/"prepared.json","reader.pt":CACHE/"reader.pt","pair.png":figure,
             "code/configs/mnist.json":SETTINGS,"code/mnist.sh":ROOT/"mnist.sh",
             "code/experiments/check_environment.py":ROOT/"experiments/check_environment.py",
             **{p.name:p for p in comparison}}
    for rel in sources():
        files["code/"+rel] = ROOT/rel
    for job in selected:
        path = root/job.id
        m = read(path/"manifest.json")
        for name in ("manifest.json","config.json","metrics.jsonl","generator.pt","gallery.png",
                     "report.json",*m["artifacts"]["retained"].values()):
            files[f"{job.id}/{name}"] = path/name
    index = {k:sha(p) for k,p in files.items()}
    def write(out):
        with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as arc:
            for k,p in files.items():
                arc.write(p,k)
            arc.writestr("sha256.json",json.dumps(index,indent=2))
    atomic(destination,write)
    with zipfile.ZipFile(destination) as arc:
        if arc.testzip() is not None:
            raise ValueError("Transfer archive CRC failed")
    print(f"Transfer {destination}  SHA-256 {sha(destination)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("check","prepare","plan","train","pilot","status","evaluate","export"))
    parser.add_argument("--device",choices=("cpu","mps"),default="mps")
    parser.add_argument("--phase",choices=("pilot","production"),default="production",help="for plan, evaluate or export")
    args = parser.parse_args()
    if args.command=="status":
        for file in sorted(RUNS.glob("*/manifest.json")):
            m,c = read(file),read(file.with_name("config.json"))
            print(c["phase"],c["device"],c["method"],observed_status(RUNS,m),f"{m['completed_steps']}/{c['steps']}",
                  "evaluated" if file.with_name("report.json").exists() else "",m.get("error",""),m["run_id"][:12])
        return
    if args.command=="prepare":
        if shutil.disk_usage(ROOT).free < 256*1024**2:
            raise OSError("Prepare needs at least 256 MiB free for raw and processed MNIST")
        assets = prepare()
        print("Prepared MNIST; validation accuracy",assets["reader_validation"]["accuracy"])
        return
    hardware(args.device)
    if args.command=="check":
        return
    if not (CACHE/"prepared.json").exists():
        raise ValueError("Run ./mnist.sh prepare first")
    assets = verify()
    phase = {"train":"production","pilot":"pilot"}.get(args.command,args.phase)
    selected = list(jobs(args.device,phase,assets))
    for j in selected:
        print(phase,j.config["method"],j.id,j.config["steps"],"updates",flush=True)
    if args.command=="plan":
        return
    torch.set_num_threads(selected[0].config["threads"])
    reasons = []
    def stop(sig, frame):
        reasons.append(("interrupted",signal.Signals(sig).name))
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig, stop)
    with lock(RUNS):
        if args.command in ("train","pilot"):
            for job in selected:
                register(RUNS,job)
        for j in selected:
            if args.command in ("evaluate","export") and not (RUNS/j.id/"manifest.json").exists():
                raise ValueError(f"Missing {j.config['method']} run; launch the matched queue first")
            m = register(RUNS,j)
            if args.command in ("evaluate","export") and m["status"]!="completed":
                raise ValueError(f"Incomplete run {j.id}")
            status = execute(RUNS,j,m,lambda step: reasons[0] if reasons else None,1,MnistTask)
            if status!="completed":
                raise RuntimeError(f"{status} at {m['completed_steps']}: {m.get('reason')}")
            report(RUNS/j.id,j,m)
            if reasons:
                raise InterruptedError("Queue interrupted; rerun the same command to continue")
        figure = pair_figure(RUNS,selected)
        comparison = compare(RUNS,selected)
        print(figure)
        if args.command=="export":
            export(RUNS,selected,figure,comparison,RUNS/(figure.stem+".zip"))


if __name__=="__main__":
    try:
        main()
    except (ValueError,RuntimeError,OSError,MemoryError) as exc:
        sys.exit(str(exc))
