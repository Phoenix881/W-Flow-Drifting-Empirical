"""Package a small standalone M4 checkout without training data or prior runs."""
import hashlib
import json
import zipfile
from pathlib import Path

from experiments.configuration import ROOT, source_files
from experiments.registry import atomic


def main():
    files = set(source_files()) | {"mnist.sh", "configs/mnist.json", "experiments/mnist.py",
                                   "experiments/mnist_kit.py", "experiments/check_environment.py",
                                   "docs/mnist.md"}
    files.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/mnist").glob("*.py"))
    hashes = {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in sorted(files)}
    out = ROOT/"results/runs/mnist-training-kit.zip"
    out.parent.mkdir(parents=True,exist_ok=True)
    def write(dest):
        with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as arc:
            for k in hashes:
                arc.write(ROOT/k,"mnist-training/"+k)
            arc.writestr("mnist-training/kit-sha256.json",json.dumps(hashes,indent=2))
    atomic(out,write)
    print(out)


if __name__=="__main__":
    main()
