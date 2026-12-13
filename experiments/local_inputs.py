"""Authenticate a single migration boundary, then use the frozen visual training tasks."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from experiments.configuration import ROOT, digest, read
from experiments.mnist_v2 import DigitTask
from experiments.registry import atomic, environment, sha
from src.kth.data import CACHE as KTH_CACHE, Clips
from src.mnist.data import CACHE as MNIST_CACHE, load_parts, verify
from src.mnist.inference import generate
from src.mnist.models import DigitReader
from src.visual_v2.evaluation import Evaluation
from src.visual_v2.models import ActionNet
from src.visual_v2.task import GeneratorTask, Geometry

METHODS = ("wflow", "drifting")


def checked(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def network(net, weights, device):
    net.load_state_dict(load(weights))
    return net.to(device).eval().requires_grad_(False)


class Parents:
    def __init__(self, kind):
        self.kind = kind
        self.record = read(ROOT / "models/catalog.json")[kind]
        self.base = self.record["continuation_step"]
        self.states, self.hashes, self.manifests = {}, {}, {}
        self.history = {}
        if kind == "video":
            self.video()
        else:
            self.image()
        left, right = (self.states[k]["config"] for k in METHODS)
        varied = {"method", "parent"}
        if any(left.get(k) != right.get(k) for k in (left.keys() | right.keys()) - varied):
            raise ValueError("Unequal parent experimental settings")

    def accept(self, method, state, checksum, c, m):
        t = state["task"]
        if (m["status"] != "completed" or state["version"] != 1 or
                m["completed_steps"] != c["steps"] or state["step"] != c["steps"] or
                c.get("offset", 0) + state["step"] != self.base or state["config"] != c or
                c["method"] != method or digest(c) != state["run_id"] or state["run_id"] != m["run_id"] or
                m["config_sha256"] != digest(c) or m["artifacts"]["final_sha256"] != checksum or
                state["environment"] != m["environment"] or set(t["streams"]) != {"data","query","reference"} or
                t["model"].keys() != t["ema"].keys() or not t["optimizer"]["state"] or
                any(float(v["step"]) != self.base for v in t["optimizer"]["state"].values())):
            raise ValueError(f"Incompatible full {method} parent")
        files = m["source"]["files"]
        if digest(files) != c["source_revision"] or m["source"]["revision"] != c["source_revision"]:
            raise ValueError("Invalid parent source revision")
        for path, h in files.items():
            checked(ROOT / path, h)
        self.states[method], self.hashes[method], self.manifests[method] = state, checksum, m

    def video(self):
        self.folder = ROOT / self.record["bundle"]
        self.index = read(checked(self.folder / "sha256.json", self.record["index_sha256"]))
        self.history = read(self.member("validation-selection.json"))["candidates"]
        for method, spec in self.record["full"].items():
            path = self.member(spec["path"])
            c = read(self.member(path.parent.name + "/config.json"))
            m = read(self.member(path.parent.name + "/manifest.json"))
            row = self.history[str(self.base)][method]
            if spec["sha256"] != row["sha256"] or row["sha256"] != self.index[spec["path"]]:
                raise ValueError("KTH endpoint disagrees with the validation archive")
            self.accept(method, load(path), spec["sha256"], c, m)

    def member(self, name):
        return checked(self.folder / name, self.index[name])

    def image(self):
        archive = checked(ROOT / self.record["archive"], self.record["sha256"])
        self.history[str(self.base)] = {}
        with ZipFile(archive) as z:
            for method, member in self.record["full"].items():
                prefix = member.rsplit("/", 1)[0] + "/"
                c, m = (json.loads(z.read(prefix + n)) for n in ("config.json","manifest.json"))
                raw = z.read(member)
                checksum = hashlib.sha256(raw).hexdigest()
                self.accept(method, load(io.BytesIO(raw)), checksum, c, m)
                rows = (json.loads(b) for b in z.open(prefix + "metrics.jsonl"))
                score = next(r["feature_frechet"] for r in rows if r["kind"] == "evaluation" and r["step"] == self.base)
                self.history[str(self.base)][method] = dict(run=m["run_id"], step=self.base, score=score, sha256=checksum)

    def historical_state(self, method, step):
        if step == self.base:
            return self.states[method]
        entry = self.history[str(step)][method]
        path = self.member(f"{entry['run']}/step-{entry['step']}.pt")
        return load(checked(path, entry["sha256"]))


def image_gallery(model, path):
    grid = generate(model, 64, 441).reshape(8,8,28,28).permute(0,2,1,3).reshape(224,224)
    image = Image.fromarray((grid*255).round().byte().numpy())
    atomic(path, lambda f: image.save(f, format="PNG"))


class ContinuedDigits(DigitTask):
    def train(self, step):
        self.global_step = self.c["offset"] + step
        return dict(global_step=self.global_step, **super().train(self.global_step))

    def evaluate(self, n):
        name = f"digits-{self.global_step:06d}.png"
        image_gallery(self.ema, self.path / name)
        return dict(global_step=self.global_step, gallery=name, **super().evaluate(n))


class Assets:
    def __init__(self, parents, device):
        self.parents, self.device = parents, device
        c = parents.states["wflow"]["config"]
        actual = environment(dict(c, device=device))
        # The only portability exception is at the authenticated external parent.
        # Native runner resumes retain their entire environment check.
        for m in parents.manifests.values():
            for key in ("precision","threads","torch","dependencies","lock_sha256"):
                if m["environment"][key] != actual[key]:
                    raise ValueError(f"Parent training runtime differs in {key}. Use the pinned .venv training environment.")
        if parents.kind == "video":
            checked(KTH_CACHE / "prepared.json", c["prepared_sha256"])
            for name, h in read(KTH_CACHE / "prepared.json")["files"].items():
                checked(KTH_CACHE / name, h)
            self.data = Clips(64)
            nets = {}
            for role, width in (("encoder",16),("evaluator",20)):
                path = parents.member(f"assets/{role}/weights.pt")
                nets[role] = network(ActionNet(width), checked(path,c["assets"][role]), device)
            self.geometry = Geometry(self.data,nets["encoder"],c["representation"],c["weights"],device)
            if any(not math.isclose(v, c["group_scales"][k], rel_tol=2e-5) for k,v in self.geometry.scales.items()):
                raise ValueError("Recomputed KTH geometry disagrees with the production parent")
            self.geometry.scales = c["group_scales"]
            self.scorer = Evaluation(self.data,nets["evaluator"],device)
        else:
            if digest(verify(MNIST_CACHE)) != c["prepared_sha256"]:
                raise ValueError("MNIST dataset, split or reader differs from production")
            self.parts = load_parts(MNIST_CACHE, ("train","validation"))
            self.reader = network(DigitReader(), MNIST_CACHE / "reader.pt", "cpu")
            self.encoder = network(DigitReader(), checked(ROOT / parents.record["encoder"], c["encoder"]), device)

    def task(self, c, path):
        origin = self.parents.states[c["method"]]["task"]
        # Adam can adopt CPU tensors by reference, including its step counters on MPS.
        # The verified parent is shared across queue rotations and historical reviews.
        state = {"task": dict(origin, optimizer=copy.deepcopy(origin["optimizer"]))}
        if self.parents.kind == "video":
            return GeneratorTask(c,self.data,self.geometry,self.scorer,path,parent=state)
        task = ContinuedDigits(c,self.parts,self.encoder,self.reader)
        task.path = path
        task.restore(state["task"])
        task.prior_seconds = 0.
        return task
