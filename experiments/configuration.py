"""Resolve M1 synthetic settings before creating any run artifacts."""
import hashlib
import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[1]
STREAMS = ("init", "data", "query", "reference", "evaluation_data", "evaluation_control", "evaluation_latent",
           "projections", "gallery", "diagnostic_data", "diagnostic_query", "diagnostic_reference")
OBJECTIVES = {
    "wflow": {"epsilon": 1., "iterations": 80, "eta": 1.},
    "drifting": {"temperatures": [0.02, 0.05, 0.2]},
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@cache
def source_files():
    files = list((ROOT / "src").glob("*.py"))
    files += [ROOT / "experiments" / name for name in (
        "configuration.py", "evaluation.py", "synthetic_task.py", "registry.py", "runner.py", "run.py")]
    files.append(ROOT / "requirements.txt")
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}


def positive(value, name, *, integer=False, minimum=0):
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= minimum
            or (integer and type(value) is not int)):
        raise ValueError(f"{name} must be {'an integer' if integer else 'finite'} > {minimum}")


def resolve(raw):
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON configuration object")
    defaults = read(ROOT / "configs/synthetic.json")
    derived = {"protocol", "probabilities", "nuisance_dimensions", "rng_seeds", "retained_steps"}
    unknown = raw.keys() - defaults.keys() - derived - {"objective"}
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    c = {**defaults, **raw}
    if c["method"] not in OBJECTIVES or c["dataset"] != "ring8":
        raise ValueError("Supported methods are wflow/drifting on ring8")
    if c["device"] not in ("cpu", "mps") or c["precision"] != "float32":
        raise ValueError("Choose CPU or MPS with float32")
    if c["phase"] not in ("smoke", "pilot", "production", "benchmark") or not isinstance(c["tag"], str) or not c["tag"].strip():
        raise ValueError("Invalid phase or empty tag")
    for k in ("dimension", "batch", "latent_dim", "depth", "width", "steps", "threads",
              "checkpoint_every", "evaluate_every", "first_eval", "periodic_samples",
              "final_samples", "projections", "chunk", "gallery_size", "diagnose_every"):
        positive(c[k], k, integer=True)
    if c["dimension"] < 2 or c["batch"] < 2:
        raise ValueError("dimension and batch must be at least two")
    positive(c["seed_id"], "seed_id", integer=True, minimum=-1)
    positive(c["lr"], "lr")
    positive(c["run_seconds"], "run_seconds")
    for k in ("lr", "run_seconds"):
        c[k] = float(c[k])
    m = c["minority_mass"]
    if type(m) not in (int, float) or not 0 < m < 1:
        raise ValueError("minority_mass must be strictly between zero and one")
    if any(unpack("f",pack("f",p))[0] == 0 for p in (m/2, (1-m)/6)):
        raise ValueError("Each target probability must be representable in FP32")
    c["minority_mass"] = float(m)
    obj = OBJECTIVES[c["method"]]
    supplied = c.get("objective", {})
    if not isinstance(supplied, dict) or supplied.keys() - obj.keys():
        raise ValueError("Objective fields must match the selected method")
    c["objective"] = {**obj, **supplied}
    if c["method"] == "wflow":
        for k,v in c["objective"].items():
            positive(v, k, integer=k=="iterations")
            if k != "iterations":
                c["objective"][k] = float(v)
    else:
        ts = c["objective"]["temperatures"]
        if not isinstance(ts, list) or not ts:
            raise ValueError("Expected nonempty temperatures list")
        for t in ts:
            positive(t, "temperature")
        c["objective"]["temperatures"] = [float(t) for t in ts]
    computed = dict(probabilities=[(1-m)/6]*6 + [m/2]*2, nuisance_dimensions=c["dimension"]-2,
                    rng_seeds={k:int(digest([c["seed_id"],k])[:15],16) for k in STREAMS},
                    retained_steps=sorted({min(c["steps"], c["first_eval"]), max(1,c["steps"]//2), c["steps"]}),
                    protocol=dict(version=1, generator="unconditional-mlp", activation="SiLU", output="linear",
                                  optimizer="Adam", betas=[.9,.999], adam_epsilon=1e-8, weight_decay=0., scheduler=None,
                                  latent_distribution="standard_normal", real_batch=c["batch"],
                                  query_batch=c["batch"], generated_reference_batch=c["batch"] if c["method"]=="wflow" else 0,
                                  radius=4., sigma=.35, minority_indices=[6,7], representation="identity",
                                  cost="half_squared_raw" if c["method"]=="wflow" else "A.6_normalized_euclidean",
                                  assignment="nearest_center_first_two", gate_quantile=.99,
                                  coverage_target_fraction=.5, projection_metric="mean_projected_W1",
                                  gate_reference="independent_identically_gated", interval="Wilson95"))
    for k,v in computed.items():
        if k in raw and raw[k] != v:
            raise ValueError(f"Incompatible derived config field {k}")
    return c | computed


@dataclass
class Job:
    config: dict
    group: str
    priority: int
    id: str


def job(raw, group="single", priority=0):
    c = resolve(raw)
    return Job(c, group, priority, digest([c, digest(source_files())]))


def suite(name, device=None):
    spec = read(ROOT / "configs/suites.json")[name]
    jobs = []
    for group in sorted(spec["groups"], key=lambda g:g["priority"]):
        for cond in group["conditions"]:
            for i,seed in enumerate(spec["seeds"]):
                for method in (("wflow","drifting") if i%2==0 else ("drifting","wflow")):
                    raw = spec["base"] | cond | dict(method=method, seed_id=seed)
                    if device:
                        raw["device"] = device
                    jobs.append(job(raw, group["name"], group["priority"]))
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("Suite contains duplicate resolved runs")
    return jobs
