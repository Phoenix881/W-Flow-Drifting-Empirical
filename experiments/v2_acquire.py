"""Resume official KTH downloads before running the frozen preprocessing recipe."""
import shutil
import subprocess
from pathlib import Path

from experiments.configuration import ROOT, read
from experiments.registry import lock, sha
from src.kth.data import BASE, CACHE


def quarantine(path):
    path.rename(path.with_name(path.name + ".invalid-" + sha(path)[:16]))


def fetch(dest, checksum, url):
    if dest.exists():
        if sha(dest) == checksum:
            return
        quarantine(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    for _ in range(4):
        if part.exists() and sha(part) == checksum:
            part.replace(dest)
            return
        args = ["curl", "--fail", "--location", "--silent", "--show-error",
                "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "90",
                "--max-time", "1200", "--output", str(part)]
        resumed = part.exists() and part.stat().st_size > 0
        if resumed:
            args.extend(["--continue-at", "-"])
        print("Resuming" if resumed else "Downloading", dest.name, flush=True)
        result = subprocess.run([*args, url])
        if result.returncode == 0 and part.is_file() and sha(part) == checksum:
            part.replace(dest)
            return
        if part.exists() and result.returncode in (0, 33, 36):
            quarantine(part)
    raise OSError(f"Could not verify {url}. Rerun the same command to resume its download.")


def main():
    if (CACHE / "prepared.json").is_file():
        return  # The existing decoder checks every prepared asset before use.
    with lock(CACHE):
        if shutil.disk_usage(CACHE).free < 8*1024**3:
            raise OSError("KTH V2 needs 8 GiB free for download, preparation and checkpoints.")
        raw = CACHE / "raw"
        raw.mkdir(exist_ok=True)
        for name, checksum in read(ROOT / "configs/kth-sources.json").items():
            fetch(raw / name, checksum, BASE + name)


if __name__ == "__main__":
    main()
