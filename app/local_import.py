"""Verify a portable continuation pair and register a reference to its immutable ZIP."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from experiments.configuration import ROOT, digest
from experiments.registry import lock, save, sha


def verify_archive(path, checksum):
    if sha(path)!=checksum:
        raise ValueError("Continuation ZIP checksum mismatch")
    with ZipFile(path) as z:
        checks = json.loads(z.read("sha256.json"))
        if set(z.namelist())!=set(checks)|{"sha256.json"} or len(z.namelist())!=len(checks)+1:
            raise ValueError("Ambiguous archive members")
        for name,h in checks.items():
            with z.open(name) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=h:
                    raise ValueError(f"Invalid archive member {name}")
        pair = json.loads(z.read("pair.json"))
        if pair["format"]!="local-visual-v1" or pair["kind"] not in ("video","image"):
            raise ValueError("Unsupported local pair")
        if pair["split"] not in ("validation","test") or any(checks.get(k)!=h for k,h in pair["files"].items()):
            raise ValueError("Invalid report split or review checksum")
        selection = pair["selection"]
        if pair["split"]=="test" and (not pair["seal"] or pair["seal"]["selected"]!=selection["selected"]):
            raise ValueError("Official report has no corresponding checkpoint seal")
        score,step = min((sum(x["score"] for x in v.values())/2,int(s)) for s,v in selection["candidates"].items()
                         if set(v)=={"wflow","drifting"} and int(s)<=pair["budget"])
        if (step!=selection["global_step"] or score!=selection["paired_mean_validation"] or
                selection["selected"]!=selection["candidates"][str(step)]):
            raise ValueError("Inconsistent validation selection")
        for method in ("wflow","drifting"):
            config = json.loads(z.read(f"lineage/{method}-config.json"))
            if (digest(config)!=pair["runs"][method] or config["method"]!=method or
                    config["migration"]["lineage"]!="local-continuation-v1" or
                    config["dataset"]!=("mnist-v2" if pair["kind"]=="image" else "kth6-v2")):
                raise ValueError("Invalid local lineage configuration")
            row = selection["selected"][method]
            name = f"states/{method}-{step}.pt"
            if checks[name]!=row["sha256"]:
                raise ValueError("Invalid selected training checksum")
            state = torch.load(io.BytesIO(z.read(name)),map_location="cpu",weights_only=True)
            weights = torch.load(io.BytesIO(z.read(method+".pt")),map_location="cpu",weights_only=True)
            if (state["run_id"]!=row["run"] or digest(state["config"])!=row["run"] or
                    state["config"]!=weights["config"] or weights["source_checkpoint"]!=row["sha256"] or
                    state["step"]!=row["step"] or state["step"]+state["config"].get("offset",0)!=step or
                    state["config"]["method"]!=method or pair["methods"][method]["config"]!=state["config"]):
                raise ValueError("Portable checkpoint disagrees with selected run")
            for key,role in (("model","ordinary"),("ema","ema")):
                a,b = state["task"][key],weights[role]
                if a.keys()!=b.keys() or not all(torch.equal(a[k],b[k]) for k in a):
                    raise ValueError("Portable weights differ from retained tensors")
            report = json.loads(z.read(method+"-report.json"))
            metrics = report["metrics"] if pair["kind"]=="video" else report
            if (metrics["split"]!=pair["split"] or weights["global_step"]!=step or
                    pair["methods"][method]["manifest"]["run_id"]!=row["run"]):
                raise ValueError("Review split or run provenance differs")
            endpoint = selection["candidates"][str(pair["budget"])][method]
            expected_run = config["parent"] if pair["budget"]==config["offset"] else pair["runs"][method]
            if (endpoint["run"]!=expected_run or
                    checks[f"states/{method}-{pair['budget']}.pt"]!=endpoint["sha256"]):
                raise ValueError("Invalid continuation endpoint")
    return pair


def publish_archive(path, checksum):
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT/"artifacts/exports").resolve()):
        raise ValueError("Place the ZIP in artifacts/exports before registering it")
    pair = verify_archive(path,checksum)
    receipt = ROOT/"models/registered"
    with lock(receipt):
        save(receipt/(checksum+".json"),dict(archive=str(path.relative_to(ROOT.resolve())),sha256=checksum,
                                             kind=pair["kind"],step=pair["selection"]["global_step"]))
    print("Verified catalog registration. Restart ./demo.sh to see the additional pair.")


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--sha256",required=True)
    args = p.parse_args()
    publish_archive(args.archive,args.sha256)
