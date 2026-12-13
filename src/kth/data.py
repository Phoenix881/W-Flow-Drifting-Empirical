"""KTH Actions. Split recordings by person before extracting disjoint source windows."""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from experiments.configuration import ROOT, read
from experiments.registry import atomic, lock, save, sha

BASE = "https://www.csc.kth.se/cvap/actions/"
CACHE = ROOT / "data/kth"
ACTIONS = ("boxing", "handclapping", "handwaving", "jogging", "running", "walking")
SUBJECTS = {"train": tuple(range(11, 19)), "validation": (19,20,21,23,24,25,1,4),
            "test": (22,2,3,5,6,7,8,9,10)}
RECORD = re.compile(r"person(\d{2})_([a-z]+)_d([1-4])")
SHAPE = (16,64,64)


def annotations(text):
    result = {}
    for line in text.splitlines():
        if not line.startswith("person"):
            continue
        key, intervals = line.split(maxsplit=1)
        if key in result or not RECORD.fullmatch(key):
            raise ValueError(f"Invalid or duplicated recording: {key}")
        if intervals.strip() == "*missing*":
            result[key] = []
            continue
        intervals = intervals.removeprefix("frames").strip()
        if not re.fullmatch(r"\d+-\d+(,\s*\d+-\d+)*", intervals):
            raise ValueError(f"Unrecognized intervals: {line}")
        result[key] = [tuple(map(int, pair.split("-"))) for pair in intervals.split(",")]
    return result


def windows(intervals, frame_count):
    """Convert inclusive one-based annotations to non-overlapping 31-frame spans."""
    next_free = 0
    for segment, (first, last) in enumerate(intervals):
        if not 1 <= first <= last:
            raise ValueError(f"Bad frame bounds {first}, {last}")
        for start in range(max(first-1,next_free), min(last,frame_count)-30, 31):
            yield segment, start
            next_free = start+31


def decode(path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run([ffmpeg, "-nostdin","-hide_banner","-threads","1","-i",str(path),
                           "-an","-vf","scale=64:48:flags=area,pad=64:64:0:8:black",
                           "-vsync","0","-pix_fmt","gray","-f","rawvideo","pipe:1"],capture_output=True)
    detail = proc.stderr.decode(errors="replace")
    header = detail.split("Stream mapping:")[0]
    if proc.returncode or not re.search(r"160x120.*?25 (?:fps|tbr)",header):
        raise ValueError(f"Unexpected KTH stream in {path.name}: {detail[:1200]}")
    return np.frombuffer(proc.stdout,np.uint8).reshape(-1,64,64)


def acquire(root, checks):
    raw = root/"raw"
    raw.mkdir(exist_ok=True)
    for name, checksum in checks.items():
        dest = raw/name
        if not dest.exists():
            def fetch(out):
                subprocess.run(["curl","--fail","--location","--silent","--show-error",
                                "--retry","3","--max-time","1200",BASE+name],stdout=out,check=True)
            atomic(dest,fetch)
        if sha(dest) != checksum:
            raise ValueError(f"Source digest mismatch in {dest}. Move the damaged file aside and rerun prepare.")


def prepare(root=CACHE):
    checks = read(ROOT/"configs/kth-sources.json")
    if set(checks) != {"00sequences.txt", *(a+".zip" for a in ACTIONS)}:
        raise ValueError("Incomplete six-action source manifest")
    with lock(root):
        marker = root/"prepared.json"
        if marker.exists():
            info = read(marker)
            if (info["sources"] != checks or info["preprocessing_sha256"] != sha(Path(__file__)) or
                    any(sha(root/k)!=v for k,v in info["files"].items())):
                raise ValueError("Incompatible prepared KTH cache; move it aside and rerun prepare")
            return info
        if shutil.disk_usage(root).free < 3*1024**3:
            raise OSError("KTH preparation needs 3 GiB free")
        acquire(root,checks)
        segments = annotations((root/"raw/00sequences.txt").read_text())
        meta, exceptions, seen = [], [], set()
        def write(out):
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                avi = Path(scratch)/"recording.avi"
                for action in ACTIONS:
                    print("Decoding",action,flush=True)
                    with zipfile.ZipFile(root/"raw"/(action+".zip")) as arc:
                        for member in sorted(arc.namelist()):
                            if not member.lower().endswith(".avi"):
                                continue
                            key = Path(member).name.removesuffix("_uncomp.avi")
                            match = RECORD.fullmatch(key)
                            if (not match or match[2]!=action or key not in segments or key in seen
                                    or Path(member).is_absolute() or ".." in Path(member).parts):
                                raise ValueError(f"Invalid archive entry {member}")
                            seen.add(key)
                            person = int(match[1])
                            split = next(k for k,v in SUBJECTS.items() if person in v)
                            with arc.open(member) as source, avi.open("wb") as dest:
                                shutil.copyfileobj(source,dest)
                            frames = decode(avi)
                            for segment,(first,last) in enumerate(segments[key]):
                                usable = min(last,len(frames))-first+1
                                if last > len(frames) or usable < 31:
                                    exceptions.append([key,segment,first,last,len(frames)])
                            for segment,start in windows(segments[key],len(frames)):
                                meta.append(dict(recording=key,person=person,action=ACTIONS.index(action),
                                                 scenario=int(match[3]),split=split,segment=segment,start=start))
                                out.write(frames[start:start+31:2].tobytes())
        atomic(root/"clips.bin",write)
        missing = set(segments)-seen
        if any(segments[key] for key in missing):
            raise ValueError(f"Missing annotated recording(s): {sorted(missing)}")
        save(root/"clips.json",meta)
        info = dict(version=1, sources=checks, url=BASE, preprocessing_sha256=sha(Path(__file__)),
                    ffmpeg=imageio_ffmpeg.get_ffmpeg_version(),decoder_sha256=sha(Path(imageio_ffmpeg.get_ffmpeg_exe())),
                    frame_shape=SHAPE, fps=25, stride=2, source_window=31,
                    recordings=len(seen),missing=sorted(missing),clipped_or_short=exceptions,
                    counts={split:[sum(r["split"]==split and r["action"]==a for r in meta)
                                   for a in range(6)] for split in SUBJECTS},
                    files={k:sha(root/k) for k in ("clips.bin","clips.json")})
        if any(min(counts)<1 for counts in info["counts"].values()):
            raise ValueError("Every partition must contain all six actions")
        save(marker,info)
        return info


class Clips:
    def __init__(self, size, root=CACHE):
        if size not in (32,64):
            raise ValueError("KTH cache supports 32 or 64 pixels")
        self.size = size
        self.meta = read(root/"clips.json")
        self.array = np.memmap(root/"clips.bin",dtype=np.uint8,mode="r",shape=(len(self.meta),*SHAPE))
        self.groups = {s:[torch.tensor([i for i,r in enumerate(self.meta)
                                       if r["split"]==s and r["action"]==a],dtype=torch.long)
                          for a in range(6)] for s in SUBJECTS}

    def pixels(self, ids):
        x = torch.from_numpy(self.array[np.asarray(ids)]).float().div_(255)
        return avg_pool2d(x[:,::2],2) if self.size==32 else x

    def draw(self, split, n, rng, balanced=False):
        labels = torch.arange(n)%6 if balanced else torch.randint(6,(n,),generator=rng)
        ids = torch.empty_like(labels)
        for a,group in enumerate(self.groups[split]):
            mask = labels==a
            count = int(mask.sum())
            if balanced and count<=len(group):
                positions = torch.randperm(len(group),generator=rng)[:count]
            else:
                positions = torch.randint(len(group),(count,),generator=rng)
            ids[mask] = group[positions]
        return ids, labels
