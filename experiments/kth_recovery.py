"""Fork the specifically verified M6 failure into a separate KTH production registry."""
from pathlib import Path
import shutil
import tempfile

import torch

from experiments.configuration import digest, read
from experiments.kth import register
from experiments.registry import compatible_environment, environment, fsync_dir, save, sha
from src.visual_v2.models import ActionNet
from src.visual_v2.preparation import store

PARENT = "3cd5ee6e165f38d020cae215586c8cf81ea89d84c4141f9c3247e915ea0efbe7"
LEGACY_SOURCE = "0c0edaf2efcd3775cbfbb85065e5eca9353da6b10e3782c043685fbd59da2b6e"
FILES = {
    "config.json": "009bbef8dca40f73c0732333b7e8afe6899a3c65cd03f9820cb5843b4c45c518",
    "manifest.json": "636a573b743ebe70d79469da5323fa5cdec27ae0035b879acca181343bbcccc2",
    "latest.pt": "fbab0f70c8fce40170172aaa38828ae6de26076d4ba0499c833558a5d9cb132d",
    "metrics.jsonl": "44169bab6fa46e68a501395882a8275af0c456946131456bf122319a243bd0dc",
    "clips-003000.gif": "7e5af0149b0a664efe87a995e12953c2489bfb2ebc2f3a14a86d542b5b07f437",
}
ORIGIN = dict(run=PARENT, step=3000, checkpoint_sha256=FILES["latest.pt"],
              metrics_sha256=FILES["metrics.jsonl"], source_revision=LEGACY_SOURCE)
POLICY = dict(marginal_l1=0.02, max_iterations=1280)


def inputs(kit, assets, device):
    """Read the operator's existing cache and bundled frozen networks without any preparation."""
    folder = kit/"results/runs/kth-v2"/PARENT
    if not (folder/"config.json").is_file() or sha(folder/"config.json") != FILES["config.json"]:
        raise ValueError(f"Expected the original extracted training kit and failed run at {folder}")
    c = read(folder/"config.json")
    cache = kit/"data/kth"
    if sha(cache/"prepared.json") != c["prepared_sha256"]:
        raise ValueError("Recovery dataset fingerprint mismatch")
    for name, checksum in read(cache/"prepared.json")["files"].items():
        if sha(cache/name) != checksum:
            raise ValueError("Recovery clip cache differs: " + name)
    networks, records = {}, {}
    for role, width in (("encoder", 16), ("evaluator", 20)):
        matches = [p for p in assets.glob(role+"-*/record.json")
                   if read(p)["weights_sha256"] == c["assets"][role]]
        if len(matches) != 1 or sha(matches[0].with_name("weights.pt")) != c["assets"][role]:
            raise ValueError("Missing or damaged frozen " + role)
        path = matches[0]
        net = ActionNet(width)
        net.load_state_dict(torch.load(path.with_name("weights.pt"), map_location="cpu", weights_only=True))
        networks[role] = net.to(device).eval().requires_grad_(False)
        records[role] = read(path), path.parent
    return cache, networks, records, folder


def inspect_parent(folder, config):
    for name, checksum in FILES.items():
        if not (folder/name).is_file() or sha(folder/name) != checksum:
            raise ValueError(f"Original failed run is missing or differs from the received evidence: {folder/name}")
    old = read(folder/"config.json")
    # The only changes at the fork are the explicitly named solver, lineage, and source revision.
    baseline = {k:v for k,v in config.items() if k not in ("sinkhorn_policy", "recovery_origin")}
    baseline["source_revision"] = LEGACY_SOURCE
    if (old != baseline or digest(old) != PARENT or config["recovery_origin"] != ORIGIN
            or config["sinkhorn_policy"] != POLICY):
        raise ValueError("Recovery configuration differs from the verified failed run")
    cp = torch.load(folder/"latest.pt", map_location="cpu", weights_only=True)
    m = read(folder/"manifest.json")
    if (cp["run_id"] != PARENT or cp["config"] != old or cp["step"] != ORIGIN["step"]
            or cp["offset"] != m["committed_bytes"] or cp["environment"] != m["environment"]
            or not compatible_environment(cp["environment"], environment(config))):
        raise ValueError("Recovery requires the original training environment and committed checkpoint")
    return cp, m


def fork(root, job, source, folder):
    """Called under the new queue lock. Publish the initialized run in one directory rename."""
    target = root/job.id
    if target.exists():
        m = register(root, job, source)
        if m.get("inputs", {}).get("recovery") != ORIGIN:
            raise ValueError("Existing run lacks the verified checkpoint origin")
        return m
    cp, old = inspect_parent(folder, job.config)
    log = (folder/"metrics.jsonl").read_bytes()
    prefix, tail = log[:cp["offset"]], log[cp["offset"]:]
    if not prefix.endswith(b"\n") or len(tail.splitlines()) != 250:
        raise ValueError("Invalid parent commit boundary")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        m = register(staging, job, source)
        dest = staging/job.id
        # The committed prefix retains its original run IDs and its exact byte offsets.
        (dest/"metrics.jsonl").write_bytes(prefix)
        (dest/"parent-uncommitted.jsonl").write_bytes(tail)
        shutil.copyfile(folder/"manifest.json", dest/"parent-manifest.json")
        shutil.copyfile(folder/"config.json", dest/"parent-config.json")
        for gallery in folder.glob("clips-*.gif"):
            shutil.copyfile(gallery, dest/gallery.name)
        if (folder/"initial.json").is_file():
            shutil.copyfile(folder/"initial.json", dest/"initial.json")
        cp.update(run_id=job.id, config=job.config)
        store(dest/"latest.pt", cp)
        m.update(status="forked", completed_steps=cp["step"], committed_bytes=cp["offset"],
                 elapsed=dict(cp["elapsed"], wall_seconds=old["elapsed"]["wall_seconds"]))
        m["inputs"]["recovery"] = ORIGIN
        m["artifacts"].update(latest_checkpoint="latest.pt", latest_sha256=sha(dest/"latest.pt"))
        save(dest/"manifest.json", m)
        dest.rename(target)
        fsync_dir(root)
    return m
