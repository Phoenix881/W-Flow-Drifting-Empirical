"""Package the tested sources plus frozen supervised assets; verify archive contents on receipt."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageSequence

from experiments.configuration import ROOT, read
from experiments import kth_recovery
from experiments.kth_v2 import ASSETS, EVIDENCE, kit_files
from experiments.registry import atomic, sha
from src.kth.data import CACHE
from src.kth.model import generate
from src.visual_v2.models import VideoGenerator as SubpixelGenerator
from src.visual_v2.resize import VideoGenerator


def verify_origin(run, config, manifest, raw, checks, archive):
    origin = config["recovery_origin"]
    if origin != kth_recovery.ORIGIN or config.get("sinkhorn_policy") != kth_recovery.POLICY:
        raise ValueError("Unknown KTH recovery origin or solver")
    if config["method"] != "wflow" or config["offset"]:
        return
    for name in ("config.json", "manifest.json"):
        if checks[run+"/parent-"+name] != kth_recovery.FILES[name]:
            raise ValueError("Incorrect recovery ancestor " + name)
    parent = json.loads(archive.read(run+"/parent-manifest.json"))
    prefix = raw[:parent["committed_bytes"]]
    tail = archive.read(run+"/parent-uncommitted.jsonl")
    if (manifest["inputs"].get("recovery") != origin or
            hashlib.sha256(prefix+tail).hexdigest() != origin["metrics_sha256"]):
        raise ValueError("Recovery log does not reconstruct the frozen failed attempt")


def pack():
    entries = {k:ROOT/k for k in kit_files()}
    for k in ("experiments/v2_kit.py","experiments/mnist_v2.py","experiments/v2_codec.py","configs/mnist-v2.json"):
        entries[k] = ROOT/k
    entries["README.md"] = ROOT/"docs/kth-recovery.md"
    settings = read(ROOT/"configs/kth-v2.json")
    for role in ("encoder","evaluator"):
        matches = []
        for f in ASSETS.glob(role+"-*/record.json"):
            r = read(f)
            recipe = r["recipe"]
            if (recipe["device"]=="mps" and recipe["data"]==sha(CACHE/"prepared.json") and
                    recipe["steps"]==settings[role+"_steps"] and recipe["batch"]==settings["encoder_batch"]
                    and recipe["lr"]==settings["encoder_lr"] and
                    all(sha(ROOT/"src/visual_v2"/k)==v for k,v in recipe["source"].items())):
                matches.append(f)
        if len(matches)!=1:
            raise ValueError("Run ./v2.sh prepare to identify one verified "+role)
        f, = matches
        weights = f.with_name("weights.pt")
        if sha(weights)!=read(f)["weights_sha256"]:
            raise ValueError("Damaged "+role)
        for path in (f,weights):
            entries[str(path.relative_to(ROOT))] = path
    dest = EVIDENCE/"kth-v2-recovery-kit.zip"
    prefix = "kth-v2-recovery/"
    def write(file):
        with zipfile.ZipFile(file,"w",zipfile.ZIP_DEFLATED) as z:
            for k,p in sorted(entries.items()):
                z.write(p,prefix+k)
            checks = {k:sha(p) for k,p in entries.items()}
            z.writestr(prefix+"kit-sha256.json",json.dumps(checks,indent=2))
            z.writestr(prefix+"SHA256SUMS","".join(f"{v}  {k}\n" for k,v in sorted(checks.items())))
    atomic(dest,write)
    print(dest,sha(dest))


def audit(path):
    torch.set_num_threads(2)
    with zipfile.ZipFile(path) as z:
        checks = json.loads(z.read("sha256.json"))
        if set(z.namelist()) != set(checks)|{"sha256.json"} or len(z.namelist())!=len(checks)+1:
            raise ValueError("Invalid file index")
        for k,v in checks.items():
            with z.open(k) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=v:
                    raise ValueError("Corrupt file "+k)
        choice = json.loads(z.read("validation-selection.json"))
        meta = json.loads(z.read("dataset/clips.json"))
        matched = {}
        for k in (k for k in checks if k.endswith("/manifest.json")):
            m = json.loads(z.read(k))
            run = k.split("/")[0]
            c = json.loads(z.read(run+"/config.json"))
            raw = z.read(run+"/metrics.jsonl")
            rows = [json.loads(line) for line in raw.splitlines()]
            origin = c.get("recovery_origin")
            if origin:
                verify_origin(run, c, m, raw, checks, z)
            training = [r for r in rows if r["kind"] == "train"]
            if c.get("sinkhorn_policy"):
                for step, row in enumerate(training, 1):
                    global_step = c["offset"] + step
                    inherited = origin and c["method"] == "wflow" and global_step <= origin["step"]
                    expected_run = origin["run"] if inherited else run
                    if (row["run_id"], row["step"], row["global_step"]) != (expected_run, step, global_step):
                        raise ValueError("Invalid update sequence in KTH production history")
                    if c["method"] == "wflow" and not inherited and not (
                            0 <= row["max_marginal_l1"] <= c["sinkhorn_policy"]["marginal_l1"]):
                        raise ValueError("W-Flow update outside the marginal tolerance")
            draws = [r["real_clip_indices"] for r in training]
            if (m["status"]!="completed" or len(draws)!=c["steps"] or
                    not all(meta[i]["split"]=="train" for row in draws for i in row)):
                raise ValueError("Invalid run history "+run)
            matched.setdefault(c["target"],[]).append(draws)
        if any(len(v)!=2 or v[0]!=v[1] for v in matched.values()):
            raise ValueError("Unmatched real draws")
        results = {}
        for method,selected in choice["selected"].items():
            cp = torch.load(io.BytesIO(z.read(method+".pt")),weights_only=True,map_location="cpu")
            src = selected["run"]+"/step-"+str(selected["step"])+".pt"
            if checks[src]!=cp["source_checkpoint"] or cp["global_step"]!=choice["global_step"]:
                raise ValueError("Incorrect selected checkpoint")
            retained = torch.load(io.BytesIO(z.read(src)),weights_only=True,map_location="cpu")
            for portable,state in (("ordinary","model"),("ema","ema")):
                left,right = cp[portable],retained["task"][state]
                if left.keys()!=right.keys() or any(not torch.equal(left[k],right[k]) for k in left):
                    raise ValueError("Portable weights differ from the retained checkpoint")
            versions = {"m5-v2-residual":SubpixelGenerator,"m5-v2-resize":VideoGenerator}
            model = versions[cp["format"]]().eval()
            model.load_state_dict(cp["ema"])
            draws = generate(model,8,cp["config"]["rng_seeds"]["gallery"]).numpy()
            expected = (draws*255).reshape(2,4,16,64,64).transpose(2,0,3,1,4).reshape(16,128,256)
            im = Image.open(io.BytesIO(z.read(method+".gif")))
            pixels = np.stack([np.asarray(f.convert("L"))[::2,::2] for f in ImageSequence.Iterator(im)])
            error = float(np.mean((expected-pixels)**2)**.5)
            if error>1:
                raise ValueError("Portable gallery replay differs")
            results[method] = error
        return dict(files=len(checks),gallery_rms_gray_levels=results,archive_sha256=sha(path))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit",type=Path)
    a = p.parse_args()
    if a.audit:
        print(json.dumps(audit(a.audit),indent=2))
    else:
        pack()
