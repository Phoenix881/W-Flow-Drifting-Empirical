"""Verify a returned ZIP against local KTH source and replay its final galleries on CPU."""
import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageSequence

from experiments.configuration import digest
from experiments.kth import source_snapshot
from src.kth.evaluation import gif
from src.kth.model import generate,load_generator


def require(condition,message):
    if not condition:
        raise ValueError(message)


def frames(file):
    with Image.open(file) as image:
        return np.stack([np.array(frame.convert("L")) for frame in ImageSequence.Iterator(image)])


def audit(archive):
    torch.set_num_threads(2)
    snapshot = source_snapshot()
    pairs,results = {},[]
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory() as temp:
        names = z.namelist()
        checks = json.loads(z.read("sha256.json"))
        require(len(names)==len(set(names)) and set(names)==set(checks)|{"sha256.json"},"Invalid file index")
        for name,expected in checks.items():
            with z.open(name) as f:
                require(hashlib.file_digest(f,"sha256").hexdigest()==expected,f"Damaged {name}")
        for rel,h in snapshot.items():
            require(checks["code/"+rel]==h,"Local scientific source differs from returned "+rel)
        assets = json.loads(z.read("dataset/prepared.json"))
        meta = json.loads(z.read("dataset/clips.json"))
        require(assets["files"]["clips.json"]==checks["dataset/clips.json"],"Invalid data index")
        for member in sorted(k for k in checks if k.endswith("/manifest.json")):
            key = member.split("/")[0]
            def payload(name):
                return z.read(key+"/"+name)
            m = json.loads(payload("manifest.json"))
            c = json.loads(payload("config.json"))
            require(key==digest(c)==m["run_id"] and m["status"]=="completed" and
                    m["completed_steps"]==c["steps"] and c["source_revision"]==digest(snapshot)
                    and c["prepared_sha256"]==digest(assets),"Incorrect run identity or completion")
            artifacts = m["artifacts"]
            require(checks[key+"/"+artifacts["final_checkpoint"]]==artifacts["final_sha256"] and
                    checks[key+"/metrics.jsonl"]==artifacts["metrics_sha256"],"Invalid final checkpoint or log")
            train_ids = []
            probes = []
            for line in payload("metrics.jsonl").splitlines():
                row = json.loads(line)
                require(row["run_id"]==key,"Mixed log")
                if row["kind"]=="train":
                    ids = row["real_clip_indices"]
                    require(row["step"]==len(train_ids)+1 and len(ids)==c["batch"]
                            and all(meta[i]["split"]=="train" for i in ids),"Invalid training row")
                    train_ids.append(ids)
                elif row["kind"]=="evaluation":
                    require(row["split"]=="validation","Unexpected split in learning curve")
                elif row["kind"]=="transport_probe":
                    probes.extend(v for values in row["plans"].values() for v in values)
            require(len(train_ids)==c["steps"],"Incomplete update history")
            pairs.setdefault(c["target"],[]).append((c["method"],digest(train_ids),c["rng_seeds"]))
            for step in c["retained_steps"]:
                filename = artifacts["retained"][str(step)]
                cp = torch.load(io.BytesIO(payload(filename)),weights_only=True,map_location="cpu")
                require(cp["run_id"]==key and cp["step"]==step and cp["config"]==c,"Bad retained checkpoint")
                require(all(t.isfinite().all() for t in cp["task"]["model"].values()),"Nonfinite weights")
                require(key+f"/clips-{c['offset']+step:06d}.gif" in checks,"Missing intermediate gallery")
            portable = Path(temp)/"generator.pt"
            portable.write_bytes(payload("generator.pt"))
            model = load_generator(portable)
            for name,t in model.state_dict().items():
                require(torch.equal(t,cp["task"]["model"][name]),"Portable and final weights disagree")
            samples = generate(model,8,c["rng_seeds"]["gallery"])
            require(samples.shape==(8,c["frames"],c["size"],c["size"]) and samples.isfinite().all()
                    and samples.min()>=0 and samples.max()<=1,"Invalid portable inference")
            replay = Path(temp)/"replay.gif"
            gif(replay,samples,32//c["frames"])
            original = frames(io.BytesIO(payload(f"clips-{c['target']:06d}.gif")))
            difference = frames(replay).astype(float)-original
            rms = float(np.sqrt(np.mean(difference**2)))
            require(rms<1,"Gallery replay differs by at least one grayscale level RMS")
            reports = [json.loads(z.read(k)) for k in checks if k.startswith(key+"/report-")]
            require(bool(reports),"No evaluation report")
            for r in reports:
                require(r["run_id"]==key and r["checkpoint"]==artifacts["final_sha256"]
                        and all(checks[key+"/"+f]==v for f,v in r["files"].items())
                        and r["metrics"]["real_counts"]==[c["report_samples"]//6]*6,"Incompatible evaluation")
            results.append(dict(id=key,method=c["method"],target=c["target"],gallery_cpu_rms=rms,
                                max_probe_l1=max(probes,default=None),splits=[r["metrics"]["split"] for r in reports]))
        require(bool(results),"No completed jobs")
        for pair in pairs.values():
            require(len(pair)==2 and {p[0] for p in pair}=={"drifting","wflow"} and pair[0][1:]==pair[1][1:],
                    "Unmatched methods, real sampling or seeds")
        final_target = max(r["target"] for r in results)
        for run in results:
            expected = "test" if c["phase"]=="production" and run["target"]==final_target else "validation"
            require(expected in run["splits"],"Missing endpoint evaluation on "+expected)
            if c["phase"]!="production":
                require(run["splits"]==["validation"],"Unexpected held-out pilot evaluation")
    return dict(files_verified=len(checks),runs=results)


def initialization(archive, output):
    """Measure the common step-zero generator on the same validation clips and latents."""
    from experiments.registry import save
    from src.kth.data import Clips, prepare
    from src.kth.evaluation import Reader
    from src.kth.task import VideoTask

    with zipfile.ZipFile(archive) as z:
        configs = [json.loads(z.read(n)) for n in z.namelist() if n.endswith("/config.json")]
    configs = [c for c in configs if c.get("phase")=="benchmark" and c["offset"]==0]
    require(len(configs)==2 and configs[0]["rng_seeds"]==configs[1]["rng_seeds"],
            "Expected the matched production-shape benchmark")
    c = configs[0]
    require(digest(prepare())==c["prepared_sha256"],"Local cache differs from the benchmark")
    output.mkdir(exist_ok=True,parents=True)
    data = Clips(c["size"])
    reader = Reader(data)
    task = VideoTask(dict(c,device="cpu"),data,reader,output)
    metrics = reader.score(task.model,c,"validation",c["report_samples"])
    gif(output/"initialization64.gif",generate(task.model,8,c["rng_seeds"]["gallery"]),32//c["frames"])
    save(output/"initialization64.json",dict(steps=0,device="cpu",reference_run_ids=[digest(x) for x in configs],
         prepared_sha256=c["prepared_sha256"],source_revision=c["source_revision"],rng_seeds=c["rng_seeds"],
         metrics=metrics))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--initialization",type=Path,metavar="OUTPUT_DIR",
                        help="also rebuild the training-only step-zero baseline using the local KTH cache")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive),indent=2))
    if args.initialization:
        initialization(args.archive,args.initialization)
