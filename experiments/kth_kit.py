"""Build a transfer kit using the exact source dependencies of the shared runner."""
import hashlib
import json
import zipfile
from experiments.configuration import ROOT,source_files
from experiments.registry import atomic


def files():
    names = set(source_files())
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/kth").glob("*.py"))
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/mnist").glob("*.py"))
    return sorted(names | {"experiments/kth.py","experiments/kth_kit.py","experiments/check_environment.py",
                           "configs/kth.json","configs/kth-requirements.txt","configs/kth-sources.json",
                           "kth.sh","docs/kth.md","tests/test_kth.py"})


def main():
    dest = ROOT/"results/m5/kth-training-kit.zip"
    dest.parent.mkdir(exist_ok=True,parents=True)
    def write(f):
        with zipfile.ZipFile(f,"w",zipfile.ZIP_DEFLATED) as z:
            checks = {}
            for name in files():
                z.write(ROOT/name,"kth-training/"+name)
                checks[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            guide = (ROOT/"docs/kth.md").read_bytes()
            z.writestr("kth-training/README.md",guide)
            checks["README.md"] = hashlib.sha256(guide).hexdigest()
            z.writestr("kth-training/kit-sha256.json",json.dumps(checks,indent=2))
    atomic(dest,write)
    print(dest)


if __name__=="__main__":
    main()
