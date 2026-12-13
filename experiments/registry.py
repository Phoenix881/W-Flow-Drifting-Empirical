"""Single-writer, crash-safe files for a local POSIX experiment registry."""
import errno
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cache
from importlib.metadata import version
from pathlib import Path

from experiments.configuration import ROOT, digest, read, source_files


def now():
    return datetime.now(timezone.utc).isoformat()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, writer):
    fd, tmp = tempfile.mkstemp(prefix="."+path.name+"-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            writer(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save(path, data):
    raw = json.dumps(data, indent=2, allow_nan=False).encode()+b"\n"
    atomic(path, lambda f:f.write(raw))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/".queue.lock").open("a+") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another writer owns this queue registry") from exc
        yield


def observed_status(root, manifest):
    """An abandoned running record can be recognized without mutating it."""
    status = manifest["status"]
    if status != "running":
        return status
    try:
        with (root/".queue.lock").open("rb") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return "running"
    except FileNotFoundError:
        pass
    return "interrupted"


@cache
def machine():
    revision = subprocess.run(["git","rev-parse","HEAD"], cwd=ROOT, capture_output=True, text=True)
    hardware = platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl","-n","machdep.cpu.brand_string"], capture_output=True, text=True)
        hardware += " " + chip.stdout.strip()
    deps = {line.split("==")[0]:version(line.split("==")[0]) for line in
            (ROOT/"requirements.txt").read_text().splitlines() if "==" in line and not line.startswith("#")}
    return dict(platform=platform.platform(), hardware=hardware.strip(), python=platform.python_version(),
                torch=deps["torch"], dependencies=deps, lock_sha256=source_files()["requirements.txt"]), revision.stdout.strip()


def environment(c):
    env, _ = machine()
    return dict(env, device=c["device"], precision=c["precision"], threads=c["threads"])


def compatible_environment(saved, actual):
    # macOS may withhold the chip name in a sandbox. Compare every known field.
    saved_chip = saved["hardware"].split(maxsplit=1)
    actual_chip = actual["hardware"].split(maxsplit=1)
    return (all(saved.get(k) == actual.get(k) for k in saved.keys() | actual.keys() if k != "hardware")
            and saved_chip[0] == actual_chip[0]
            and (len(saved_chip)==1 or len(actual_chip)==1 or saved_chip==actual_chip))


def register(root, job):
    path = root/job.id
    path.mkdir(exist_ok=True)
    manifest = path/"manifest.json"
    config = path/"config.json"
    if manifest.exists():
        m = read(manifest)
        if (m["run_id"] != job.id or m["config_sha256"] != digest(job.config) or
                read(config) != job.config or m["source"]["revision"] != digest(source_files())):
            raise ValueError(f"Incompatible registry config in {path}")
        return m
    if any(p.name != "config.json" for p in path.iterdir()):
        raise ValueError(f"Missing manifest in existing run directory {path}")
    if config.exists() and read(config) != job.config:
        raise ValueError(f"Incompatible existing configuration in {path}")
    save(config, job.config)
    c = job.config
    _, base = machine()
    m = dict(schema_version=2, run_id=job.id, config_sha256=digest(c), phase=c["phase"],
             status="pending", attempt=0, history=[], completed_steps=0, committed_bytes=0,
             source=dict(kind="source_snapshot_sha256", revision=digest(source_files()),
                         files=source_files(), git_base=base), seed_id=c["seed_id"], rng_seeds=c["rng_seeds"],
             environment=environment(c), inputs=dict(dataset_version="ring8-v1",
             representation_version="raw-identity-v1", evaluation_protocol="ring-plane-gate99-v1"),
             artifacts=dict(resolved_config="config.json", metrics="metrics.jsonl"),
             elapsed=dict(training_seconds=0., evaluation_seconds=0., io_seconds=0., wall_seconds=0.))
    save(manifest,m)
    return m


def recoverable(exc):
    return isinstance(exc, OSError) and exc.errno in {errno.EINTR,errno.EAGAIN,errno.ETIMEDOUT}
