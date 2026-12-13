"""Validation selection, one official seal, and portable checked exports for the local fork."""
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from experiments.configuration import ROOT, digest, read
from experiments.local_inputs import Assets, METHODS, checked, image_gallery, load
from experiments.mnist_v2 import load_generator as load_digits
from experiments.registry import atomic, save, sha
from src.kth.evaluation import gif, neighbors, rng
from src.kth.model import generate
from src.mnist.data import CACHE as MNIST_CACHE, load_parts
from src.mnist.evaluation import evaluate
from src.visual_v2.evaluation import blind_sheet, latency
from src.visual_v2.resize import load_generator as load_video


def shared_budget(parents, manifests):
    shared = set.intersection(*({int(s) for s in m["artifacts"].get("retained",{})} for m in manifests.values()))
    return parents.base + max(shared, default=0)


def select(path, parents, manifests, budget):
    scores = dict(parents.history)
    metric = "selection_score" if parents.kind=="video" else "feature_frechet"
    for method,m in manifests.items():
        folder = path / m["run_id"]
        retained = m["artifacts"].get("retained",{})
        if not retained:
            continue
        with (folder/"metrics.jsonl").open("rb") as log:
            for line in log:
                if log.tell() > m["committed_bytes"]:
                    break
                row = json.loads(line)
                step = row["step"]
                if row["kind"] != "evaluation" or str(step) not in retained or parents.base+step > budget:
                    continue
                if row["split"]!="validation" or row["n"] != (96 if parents.kind=="video" else 500):
                    raise ValueError("Incompatible retained validation score")
                scores.setdefault(str(parents.base+step),{})[method] = dict(run=m["run_id"],step=step,
                    score=row[metric],sha256=sha(folder/retained[str(step)]))
    pairs = {s:v for s,v in scores.items() if int(s)<=budget and set(v)==set(METHODS)}
    if str(budget) not in pairs:
        raise ValueError("No committed matched validation pair at requested update")
    avg, step = min((sum(x["score"] for x in v.values())/2,int(s)) for s,v in pairs.items())
    return dict(metric=metric, global_step=step, paired_mean_validation=avg,
                selected=pairs[str(step)], candidates=pairs)


def snapshot(path, parents, method, global_step, row):
    if global_step <= parents.base:
        state = parents.historical_state(method,global_step)
        m = (parents.manifests[method] if global_step==parents.base else
             read(parents.member(row["run"]+"/manifest.json")))
    else:
        folder = path/row["run"]
        state = load(checked(folder/f"step-{row['step']}.pt", row["sha256"]))
        m = read(folder/"manifest.json")
    c = state["config"]
    if (digest(c)!=state["run_id"] or state["run_id"]!=row["run"] or state["step"]!=row["step"]
            or c["method"]!=method or c.get("offset",0)+state["step"]!=global_step):
        raise ValueError("Invalid retained checkpoint identity")
    return state,m


def verify_review(folder):
    pair = read(folder/"pair.json")
    for name, h in pair["files"].items():
        checked(folder/name,h)
    return pair


def review(path, parents, manifests, budget, split, device):
    choice = select(path,parents,manifests,budget)
    picked = choice["global_step"]
    seal = dict(budget=budget, device=device, runs={k:m["run_id"] for k,m in manifests.items()},
                global_step=picked, selected=choice["selected"])
    folder = path/f"review-{budget}-{split}"
    if split=="test":
        # Shared by CPU and MPS branches. Freeze before loading any held-out partition.
        marker = path.parent/"official.json"
        if marker.exists() and read(marker)!=seal:
            raise ValueError("This study already has a different official endpoint")
        if not marker.exists():
            save(marker,seal)
    if folder.exists():
        pair = verify_review(folder)
        if pair["selection"]!=choice or pair["seal"]!=(seal if split=="test" else None):
            raise ValueError("Existing review differs from the recorded decision")
        return folder
    assets = Assets(parents,device)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        out = Path(tmp)/"review"
        out.mkdir()
        models, entries = {}, {}
        for method,row in choice["selected"].items():
            cp,m = snapshot(path,parents,method,picked,row)
            c = cp["config"]
            weights = dict(format="m5-v2-resize" if parents.kind=="video" else "mnist-v2",
                           ordinary=cp["task"]["model"],ema=cp["task"]["ema"],config=c,
                           global_step=picked,source_checkpoint=row["sha256"])
            portable = out/(method+".pt")
            torch.save(weights,portable)
            if parents.kind=="video":
                model = load_video(portable,device)
                gallery = generate(model,8,c["rng_seeds"]["gallery"])
                gif(out/(method+".gif"),gallery,2)
                report = dict(source=row,metrics=assets.scorer(model,c,split,240),
                              nearest_training=neighbors(assets.data,gallery[:4]),batch1_latency_s=latency(model,device))
            else:
                model = load_digits(portable)
                image_gallery(model,out/(method+".png"))
                part = assets.parts["validation"] if split=="validation" else load_parts(MNIST_CACHE,("test",))["test"]
                report = evaluate(model,assets.reader,part,c,10000 if split=="test" else 500,split)
            models[method] = model
            save(out/(method+"-report.json"),report)
            entries[method] = dict(config=c,manifest=m,source=row)
        if parents.kind=="video":
            ids,_ = assets.data.draw(split,6,rng(1931),balanced=True)
            blind_sheet(out/"blinded",assets.data.pixels(ids),models,c["rng_seeds"]["gallery"])
            save(out/"reference-ids.json",ids.tolist())
        files = {str(f.relative_to(out)):sha(f) for f in out.rglob("*") if f.is_file()}
        save(out/"pair.json",dict(format="local-visual-v1", kind=parents.kind, split=split, budget=budget,
                                 selection=choice, methods=entries, files=files, runs=seal["runs"],
                                 seal=seal if split=="test" else None))
        out.rename(folder)
    print(f"Selected matched {picked:,} EMA pair by validation {choice['metric']} ({choice['paired_mean_validation']:.6f})")
    return folder


def transfer(folder,path,parents,manifests,budget,publish=False,dest=None):
    from app.local_import import verify_archive, publish_archive
    pair = verify_review(folder)
    dest = dest or ROOT/"artifacts/exports"
    dest.mkdir(parents=True,exist_ok=True)
    archive = dest/f"{parents.kind}-{path.name}-{budget}-{pair['split']}-{digest(pair)[:12]}.zip"
    def write(out):
        checks = {}
        with ZipFile(out,"w",ZIP_DEFLATED,compresslevel=1) as z:
            def add(name,file):
                z.write(file,name)
                checks[name] = sha(file)
            def raw(name,data):
                z.writestr(name,data)
                checks[name] = hashlib.sha256(data).hexdigest()
            for f in sorted(folder.rglob("*")):
                if f.is_file():
                    add(str(f.relative_to(folder)),f)
            for method in METHODS:
                run = manifests[method]["run_id"]
                add(f"lineage/{method}-config.json",path/run/"config.json")
                add(f"lineage/{method}-manifest-at-export.json",path/run/"manifest.json")
                source = manifests[method]["source"]["files"]
                for step in sorted({budget,pair["selection"]["global_step"]}):
                    row = pair["selection"]["candidates"][str(step)][method]
                    name = f"states/{method}-{step}.pt"
                    if step > parents.base:
                        f = path/row["run"]/f"step-{row['step']}.pt"
                    elif parents.kind=="video":
                        f = parents.member(f"{row['run']}/step-{row['step']}.pt")
                    else:
                        with ZipFile(ROOT/parents.record["archive"]) as original:
                            raw(name,original.read(parents.record["full"][method]))
                        f = None
                    if f is not None:
                        add(name,checked(f,row["sha256"]))
                    if checks[name]!=row["sha256"]:
                        raise ValueError(f"Checkpoint changed during export: {name}")
                if budget>parents.base:
                    cp,_ = snapshot(path,parents,method,budget,pair["selection"]["candidates"][str(budget)][method])
                    with (path/run/"metrics.jsonl").open("rb") as log:
                        raw(f"lineage/{method}-metrics.jsonl",log.read(cp["offset"]))
            add("lineage/origin.json",path/"lineage.json")
            if parents.kind == "video":
                add("dataset/prepared.json",parents.member("dataset/prepared.json"))
                add("dataset/clips.json",parents.member("dataset/clips.json"))
                for role in ("encoder","evaluator"):
                    for file in ("weights.pt","record.json"):
                        key = f"assets/{role}/{file}"
                        add(key,parents.member(key))
            else:
                add("dataset/prepared.json",MNIST_CACHE/"prepared.json")
                add("assets/reader.pt",MNIST_CACHE/"reader.pt")
                add("assets/encoder.pt",ROOT/parents.record["encoder"])
            # The digit loader imports the shared KTH registration and kit helpers.
            for name in ("experiments/kth_kit.py","experiments/mnist_v2.py"):
                if name not in source:
                    add("code/"+name,ROOT/name)
            for name,h in source.items():
                add("code/"+name,checked(ROOT/name,h))
            raw("sha256.json",json.dumps(checks,sort_keys=True).encode())
    if not archive.exists():
        if shutil.disk_usage(dest).free < 512*1024**2:
            raise OSError("Portable export needs 512 MiB free")
        atomic(archive,write)
    checksum = sha(archive)
    metadata = verify_archive(archive,checksum)
    if metadata != pair:
        raise ValueError("Export disagrees with the recorded review")
    if publish:
        publish_archive(archive,checksum)
    print(f"Export {archive}\nSHA-256 {checksum}",flush=True)
    return archive
