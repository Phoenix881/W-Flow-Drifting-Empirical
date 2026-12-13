"""One resumable task at a time. All mutations run under the registry writer lock."""
import json
import os
import shutil
from time import monotonic

import torch

from experiments.registry import atomic, compatible_environment, environment, fsync_dir, now, recoverable, save, sha
from experiments.synthetic_task import SyntheticTask

TASKS = {"ring8": SyntheticTask}
TERMINAL = {"completed", "failed", "timed_out"}


def restore(path, job, m, task):
    cp = torch.load(path/"latest.pt", map_location="cpu", weights_only=True)
    if (cp["version"] != 1 or cp["run_id"] != job.id or cp["config"] != job.config or
            not compatible_environment(cp["environment"],environment(job.config)) or not 0 <= cp["step"] <= job.config["steps"]):
        raise ValueError("Incompatible checkpoint configuration, source, environment or update")
    if m["completed_steps"] > cp["step"] or cp["offset"] < m["committed_bytes"]:
        raise ValueError("Checkpoint predates a committed manifest")
    if (m["completed_steps"] == cp["step"] and "latest_sha256" in m["artifacts"]
            and sha(path/"latest.pt") != m["artifacts"]["latest_sha256"]):
        raise ValueError("Committed checkpoint checksum mismatch")
    task.restore(cp["task"])
    return cp


def reconcile(log, offset, path, attempt):
    size = log.seek(0, os.SEEK_END)
    if size < offset:
        raise ValueError("Metrics log is shorter than checkpoint commit")
    if size > offset:
        log.seek(offset)
        with (path/f"uncommitted-attempt-{attempt}.jsonl").open("xb") as tail:
            shutil.copyfileobj(log, tail)
        log.truncate(offset)
        log.seek(offset)


def retain(path, step):
    target = path/f"step-{step}.pt"
    if target.exists():
        if not os.path.samefile(path/"latest.pt", target) and sha(target) != sha(path/"latest.pt"):
            raise ValueError(f"Conflicting retained checkpoint {target}")
    else:
        os.link(path/"latest.pt", target)
        fsync_dir(path)
    return target.name


def attempt(root, job, m, stop_reason, task_factory=None):
    path = root/job.id
    c = job.config
    latest = path/"latest.pt"
    manifest = path/"manifest.json"
    start = monotonic()
    prior_wall = m["elapsed"]["wall_seconds"]
    previous = m["status"]
    if previous == "running":
        m["history"][-1].update(status="interrupted", reason="writer exited without closing attempt")
    m["attempt"] += 1
    m.update(status="running", started_at=m.get("started_at",now()), owner_pid=os.getpid())
    m.pop("finished_at", None)
    m.pop("error", None)
    m.pop("reason", None)
    m.pop("recoverable", None)
    m["history"].append(dict(attempt=m["attempt"], started_at=now(), status="running",
                             observed_hardware=environment(c)["hardware"]))
    save(manifest,m)

    def wall():
        return prior_wall+monotonic()-start

    def finish(status, reason=None):
        m.update(status=status, finished_at=now())
        m["elapsed"]["wall_seconds"] = wall()
        m["history"][-1].update(status=status, finished_at=m["finished_at"])
        if reason:
            m["history"][-1]["reason"] = reason
            m["reason"] = reason
        if status in {"timed_out","failed"}:
            m["error"] = reason
        save(manifest,m)
        return status

    try:
        if shutil.disk_usage(path).free < 128*1024**2:
            raise OSError("Less than 128 MiB free in registry")
        if not compatible_environment(m["environment"],environment(c)):
            raise ValueError("Installed environment differs from registered environment")
        task = (task_factory or TASKS[c["dataset"]])(c)
        elapsed = m["elapsed"].copy()
        with (path/"metrics.jsonl").open("a+b") as log:
            step = 0
            def record(kind, **fields):
                t = monotonic()
                row = dict(run_id=job.id, step=step, kind=kind, training_seconds=elapsed["training_seconds"],
                           real_observations=step*c["batch"], **fields)
                log.write(json.dumps(row, separators=(",",":"), allow_nan=False).encode()+b"\n")
                log.flush()
                elapsed["io_seconds"] += monotonic()-t

            def publish():
                before = monotonic()
                m.update(completed_steps=step, committed_bytes=log.tell(), resources=task.resources())
                m["elapsed"] = dict(elapsed, wall_seconds=wall())
                m["artifacts"]["latest_checkpoint"] = latest.name
                m["artifacts"]["latest_sha256"] = sha(latest)
                if step in c["retained_steps"]:
                    name = retain(path,step)
                    m["artifacts"].setdefault("retained",{})[str(step)] = name
                save(manifest,m)
                elapsed["io_seconds"] += monotonic()-before

            def checkpoint():
                t = monotonic()
                log.flush()
                os.fsync(log.fileno())
                cp = dict(version=1, run_id=job.id, config=c, environment=m["environment"],
                          step=step, elapsed=dict(elapsed,wall_seconds=wall()), offset=log.tell(), task=task.state())
                atomic(latest, lambda f:torch.save(cp,f))
                elapsed["io_seconds"] += monotonic()-t
                publish()

            if previous == "pending":
                if latest.exists() or log.tell():
                    raise ValueError("Pending run already contains training artifacts")
                checkpoint()
            else:
                cp = restore(path,job,m,task)
                step = cp["step"]
                # The checkpoint can be one transaction ahead of the manifest after a hard kill.
                if step != m["completed_steps"]:
                    elapsed = cp["elapsed"].copy()
                    prior_wall = max(prior_wall,elapsed["wall_seconds"])
                reconcile(log,cp["offset"],path,m["attempt"])
                publish()

            while step < c["steps"]:
                signal = stop_reason(step)
                if signal or wall() >= c["run_seconds"]:
                    if step != m["completed_steps"]:
                        checkpoint()
                    if signal:
                        return finish(*signal)
                    return finish("timed_out","Cumulative per-run wall budget exhausted")
                step += 1
                t = monotonic()
                result = task.train(step)
                elapsed["training_seconds"] += monotonic()-t
                record("train", **result)
                evaluate_now = step in c["retained_steps"] or step % c["evaluate_every"] == 0
                if step % c["diagnose_every"] == 0 or step == c["steps"]:
                    t = monotonic()
                    probe = task.diagnose()
                    elapsed["evaluation_seconds"] += monotonic()-t
                    if probe:
                        record(**probe)
                if evaluate_now:
                    t = monotonic()
                    n = c["final_samples"] if step == c["steps"] else c["periodic_samples"]
                    metrics = task.evaluate(n)
                    elapsed["evaluation_seconds"] += monotonic()-t
                    record("evaluation", **metrics)
                if evaluate_now or step % c["checkpoint_every"] == 0:
                    checkpoint()
            final = path/m["artifacts"]["retained"][str(step)]
            m["artifacts"].update(final_checkpoint=final.name, final_sha256=sha(final),
                                  metrics_sha256=sha(path/"metrics.jsonl"))
            m["elapsed"]["io_seconds"] = elapsed["io_seconds"]
            return finish("completed")
    except Exception as exc:
        m["recoverable"] = recoverable(exc) and latest.is_file()
        return finish("failed",f"{type(exc).__name__}: {exc}")


def execute(root, job, manifest, stop_reason, retries, task_factory=None):
    status = manifest["status"]
    if status == "completed":
        path = root/job.id
        final = path/manifest["artifacts"]["final_checkpoint"]
        if (sha(final) != manifest["artifacts"]["final_sha256"] or
                sha(path/"metrics.jsonl") != manifest["artifacts"]["metrics_sha256"] or
                (path/"metrics.jsonl").stat().st_size != manifest["committed_bytes"]):
            raise ValueError(f"Completed run {job.id} has damaged artifacts")
    if status in TERMINAL:
        return status
    while True:
        status = attempt(root,job,manifest,stop_reason,task_factory)
        if (status != "failed" or not manifest.get("recoverable") or
                manifest.get("retries_used",0) >= retries or stop_reason(manifest["completed_steps"])):
            return status
        manifest["retries_used"] = manifest.get("retries_used",0)+1
