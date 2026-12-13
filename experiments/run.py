"""Local serial experiment queue. See python -m experiments.run --help."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import re
import signal
import sys
from pathlib import Path
from time import monotonic

from experiments.configuration import ROOT, digest, job, read, suite
from experiments.registry import lock, observed_status, register
from experiments.runner import execute

DEFAULT_ROOT = ROOT/"results/runs"


def summary(jobs, root):
    rows = []
    for j in jobs:
        manifest = root/j.id/"manifest.json"
        m = read(manifest) if manifest.exists() else {}
        rows.append(dict(id=j.id, group=j.group, priority=j.priority, method=j.config["method"],
                         seed=j.config["seed_id"], batch=j.config["batch"], dimension=j.config["dimension"],
                         minority_mass=j.config["minority_mass"], steps=j.config["steps"],
                         status=observed_status(root,m) if m else "pending", registered=bool(m),
                         completed_steps=m.get("completed_steps",0), reason=m.get("error",m.get("reason"))))
    return dict(counts=dict(Counter(r["status"] for r in rows)), jobs=rows)


def stored(root):
    return [read(f) for f in sorted(root.glob("*/manifest.json"))]


def select(args):
    if args.config:
        c = read(args.config)
        if args.device:
            c["device"] = args.device
        return [job(c)]
    return suite(args.suite,args.device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for action in ("run","resume","dry-run","inspect"):
        sub = subs.add_parser(action)
        sub.add_argument("--root",type=Path,default=DEFAULT_ROOT)
        if action == "resume":
            sub.add_argument("id")
        else:
            group = sub.add_mutually_exclusive_group(required=action!="inspect")
            group.add_argument("--config",type=Path)
            group.add_argument("--suite",choices=read(ROOT/"configs/suites.json"))
            sub.add_argument("--device",choices=("cpu","mps"))
        if action in ("run","resume"):
            sub.add_argument("--max-seconds",type=float)
            sub.add_argument("--deadline",type=datetime.fromisoformat,help="ISO timestamp with UTC offset")
            sub.add_argument("--retries",type=int,default=1,choices=range(4))
    args = parser.parse_args(argv)
    root = args.root
    if args.action == "inspect" and not (args.suite or args.config):
        rows = [{k:m.get(k) for k in ("run_id","status","completed_steps","owner_pid","attempt","error","elapsed")}
                for m in stored(root)]
        for row in rows:
            row["status"] = observed_status(root,row)
        print(json.dumps(dict(counts=dict(Counter(r["status"] for r in rows)),jobs=rows),indent=2))
        return 0
    if args.action == "resume":
        if not re.fullmatch("[a-f0-9]{64}",args.id):
            parser.error("Expected the full run ID")
        j = job(read(root/args.id/"config.json"))
        if j.id != args.id:
            parser.error("Source or configuration changed; restore the recorded source before resuming")
        jobs = [j]
    else:
        jobs = select(args)
    if args.action in ("dry-run","inspect"):
        print(json.dumps(summary(jobs,root),indent=2))
        return 0
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be finite and positive")
    if args.deadline and args.deadline.utcoffset() is None:
        parser.error("--deadline requires an explicit timezone offset")
    end = monotonic() + (args.max_seconds if args.max_seconds is not None else math.inf)
    interrupted = []
    def handle(signum, frame):
        interrupted.append(signal.Signals(signum).name)
    def stop_reason(step):
        if interrupted:
            return "interrupted",interrupted[0]
        if monotonic() >= end or (args.deadline and datetime.now(args.deadline.tzinfo) >= args.deadline):
            return "stopped","Queue budget or deadline reached"
        return None

    handlers = {s:signal.signal(s,handle) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        with lock(root):
            existing = {m["config_sha256"]:m["run_id"] for m in stored(root)}
            for j in jobs:
                old = existing.get(digest(j.config))
                if old and old != j.id:
                    raise ValueError(f"Run {old} already uses this config under another source; restore source or change tag")
            manifests = [register(root,j) for j in jobs]
            for j,m in zip(jobs,manifests):
                if stop_reason(0):
                    break
                previously = m["status"]
                status = execute(root,j,m,stop_reason,args.retries)
                print(f"{j.id} {status}" + (" (skipped)" if previously=="completed" else ""),flush=True)
            counts = summary(jobs,root)["counts"]
            print(json.dumps(dict(counts=counts,queue_stop=stop_reason(0))),flush=True)
            if interrupted:
                return 128+signal.Signals[interrupted[0]].value
            return 0 if counts.get("completed",0)==len(jobs) else 1
    finally:
        for s,handler in handlers.items():
            signal.signal(s,handler)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Queue error: {exc}")
