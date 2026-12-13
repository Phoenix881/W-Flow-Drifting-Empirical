"""Archive the recorded configs, manifests, logs and retained weights by run ID."""
import argparse
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.aggregate import table
from experiments.configuration import ROOT, digest, read, suite
from experiments.registry import sha


def archive(root, out, names):
    out.mkdir(parents=True, exist_ok=True)
    inventory = []
    for name in names:
        for j in suite(name):
            path = root/j.id
            m = read(path/"manifest.json")
            if m["status"] != "completed" or m["run_id"] != j.id:
                raise ValueError(f"Incomplete run {j.id}")
            if (digest(read(path/"config.json")) != m["config_sha256"]
                    or sha(path/"metrics.jsonl") != m["artifacts"]["metrics_sha256"]
                    or sha(path/m["artifacts"]["final_checkpoint"]) != m["artifacts"]["final_sha256"]):
                raise ValueError(f"Artifact integrity check failed for {j.id}")
            files = ["config.json","manifest.json","metrics.jsonl",*m["artifacts"]["retained"].values()]
            dest = out/(j.id+".zip")
            if dest.exists():
                raise FileExistsError(dest)
            fd, tmp = tempfile.mkstemp(dir=out)
            os.close(fd)
            try:
                with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as z:
                    for file in files:
                        z.write(path/file,arcname=j.id+"/"+file)
                with ZipFile(tmp) as z:
                    if z.testzip() is not None:
                        raise IOError(f"Archive CRC failure for {j.id}")
                os.replace(tmp,dest)
                inventory.append(dict(suite=name,id=j.id,filename=dest.name,archive_bytes=dest.stat().st_size,
                                      sha256=sha(dest)))
            finally:
                Path(tmp).unlink(missing_ok=True)
    table(out/"index.csv",inventory,list(inventory[0]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"results/runs")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--suites",nargs="+",required=True)
    args=p.parse_args()
    archive(args.root,args.out,args.suites)
