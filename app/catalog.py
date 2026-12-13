"""Read-only demo catalog. Browser IDs never resolve to user-supplied paths."""
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import logging
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from experiments.configuration import ROOT, digest
from experiments.registry import sha

METHODS = ("wflow", "drifting")
M3 = Path("results/m3")
M4 = Path("models/mnist-6000")
KTH = Path("results/m5-v2")
IMPORTS = Path("demo-artifacts/kth")
MNIST_V2_SHA = "7c3ff7a021a3fd033fce5d1793a1d0f80bad5329b71e8f974a02ff3e851502fe"
KTH_PILOT_SHA = {
    "wflow": "eaf65e75bcb853723593f81f3a387946df7e3d57ceed2ccc37f33a988db1ad00",
    "drifting": "670141f92b98aeb2a1c8d97862683acffbe71cd85c8b9588fb8fc93c05077229",
}


def table(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class Artifact:
    path: Path
    member: str = ""
    checksum: str = ""

    def read(self):
        if self.checksum and sha(self.path) != self.checksum:
            raise ValueError("Artifact checksum failed.")
        if self.member:
            with ZipFile(self.path) as archive:
                return archive.read(self.member)
        return self.path.read_bytes()

    def json(self):
        return json.loads(self.read())

    def checkpoint(self):
        return io.BytesIO(self.read())


@dataclass(frozen=True)
class Model:
    id: str
    lab: str
    variant: str
    label: str
    checkpoint: Artifact
    config: dict
    manifest: dict
    step: int
    frozen: dict
    split: str
    weights: tuple[str, ...] = ("ordinary",)
    timing: tuple[int, int] = ()
    review_budget: int | None = None

    @property
    def match(self):
        c = self.config
        return (self.lab, self.variant, c.get("minority_mass"), c.get("dimension"),
                c["batch"], c["seed_id"], self.step)

    @property
    def preferred(self):
        return (self.variant.startswith("local-") and self.split == "test"
                and self.review_budget == 100000 and self.step == {"image": 95000, "video": 90000}.get(self.lab))

    def public(self):
        c = self.config
        environment = self.manifest.get("environment", {})
        return dict(id=self.id, lab=self.lab, variant=self.variant, label=self.label, preferred=self.preferred,
                    method=c["method"], phase=c["phase"], target=c.get("minority_mass"),
                    dimension=c.get("dimension"), batch=c["batch"], training_seed=c["seed_id"],
                    step=self.step, weights=self.weights, latent_dim=c.get("latent_dim", 128),
                    training_budget=self.review_budget or c.get("target", c["steps"]), training_device=c["device"],
                    training_hardware=environment.get("hardware"), precision=c["precision"],
                    evaluation_latent=c.get("rng_seeds", {}).get("evaluation_latent"),
                    evaluation_data=c.get("rng_seeds", {}).get("evaluation_data"),
                    run_id=self.manifest["run_id"], checksum=self.checkpoint.checksum,
                    checksum_kind="archive" if self.checkpoint.member else "checkpoint",
                    representation=c.get("representation", c.get("protocol", {}).get("representation",
                                             "multiscale learned and pixel features")),
                    output_shape=self.output_shape, parameters=self.manifest.get("resources", {}).get("parameters"),
                    timing=dict(zip(("source_fps", "stride"), self.timing)),
                    frozen=self.frozen, split=self.split, elapsed=self.manifest.get("elapsed", {}))

    @property
    def output_shape(self):
        if self.lab == "synthetic":
            return (self.config["dimension"],)
        if self.lab == "image":
            return (1, 28, 28)
        return (self.config["frames"], self.config["size"], self.config["size"])


def synthetic(root):
    base = root / M3
    index = {row["id"]: row for row in table(base / "evidence/index.csv")}
    final = {row["id"]: row for row in table(base / "tables/runs.csv") if row["suite"] == "m3-core"}
    evaluations = {(row["id"], int(row["step"])): row for row in table(base / "tables/learning.csv")
                   if row["suite"] == "m3-core"}
    for job in Artifact(base / "production-freeze.json").json()["jobs"]:
        run, c = job["id"], job["config"]
        item = index.get(run)
        archive = base / "evidence" / f"{run}.zip"
        if item is None or not archive.is_file() or run not in final:
            continue
        try:
            with ZipFile(archive) as bundle:
                manifest = json.loads(bundle.read(f"{run}/manifest.json"))
                if (manifest["status"] != "completed" or manifest["run_id"] != run
                        or manifest["config_sha256"] != digest(c)
                        or json.loads(bundle.read(f"{run}/config.json")) != c):
                    raise ValueError("Incompatible M3 manifest")
                for step, name in manifest["artifacts"]["retained"].items():
                    step = int(step)
                    if step not in c["retained_steps"] or f"{run}/{name}" not in bundle.namelist():
                        continue
                    metrics = final[run] if step == c["steps"] else evaluations.get((run, step), {})
                    yield Model(f"m3-{run[:12]}-{step}", "synthetic", "m3", "Eight-mode Gaussian mixture",
                                Artifact(archive, f"{run}/{name}", item["sha256"]), c, manifest,
                                step, metrics, "simulation")
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            logging.warning("M3 archive %s unavailable: %s", run[:12], exc)


def validate_manifest(c, m):
    if (m["status"] != "completed" or m["completed_steps"] != c["steps"]
            or digest(c) != m["config_sha256"] or c["method"] not in METHODS):
        raise ValueError("Model run metadata is inconsistent.")


def mnist(root):
    catalog = root / "models/catalog.json"
    locations = Artifact(catalog).json() if catalog.is_file() else {}
    base = root / locations.get("original_mnist", M4)
    if base.is_dir():
        try:
            index = Artifact(base / "sha256.json").json()
            for path in sorted(base.glob("*/config.json")):
                folder = path.parent
                def artifact(name):
                    member = str(Path(folder.name) / name)
                    return Artifact(base / member, checksum=index[member])
                c, m = artifact("config.json").json(), artifact("manifest.json").json()
                validate_manifest(c, m)
                report = artifact("report.json").json()
                cp = artifact("generator.pt")
                if (cp.path.is_file() and c["dataset"] == "mnist" and c["phase"] == "production"
                        and report["run_id"] == m["run_id"]
                        and report["checkpoint_sha256"] == m["artifacts"]["final_sha256"]
                        and report["result"]["split"] == "test"):
                    yield Model(f"mnist-m4-{c['method']}-{c['steps']}", "image", "m4",
                                "MNIST · Original M4", cp, c, m, c["steps"], report, "test")
        except (OSError, ValueError, KeyError) as exc:
            logging.warning("M4 intake unavailable: %s", exc)

    archive = root / locations.get("image", {}).get("archive", "models/mnist-20000.zip")
    if not archive.is_file():
        return
    if sha(archive) != MNIST_V2_SHA:
        logging.warning("Unrecognized MNIST V2 ZIP checksum")
        return
    try:
        with ZipFile(archive) as bundle:
            for method in METHODS:
                prefix = f"mnist-v2-20k/{method}"
                def read(name):
                    return json.loads(bundle.read(f"{prefix}/{name}"))
                c, m, report = read("config.json"), read("manifest.json"), read("report.json")
                validate_manifest(c, m)
                member = f"{prefix}/mnist-v2.pt"
                if (member in bundle.namelist() and c["dataset"] == "mnist-v2" and c["method"] == method
                        and c["phase"] == "production" and report["split"] == "test"):
                    yield Model(f"mnist-v2-{method}-{c['steps']}", "image", "mnist-v2",
                                "MNIST · Residual V2", Artifact(archive, member, MNIST_V2_SHA),
                                c, m, c["steps"], report, "test", ("ema", "ordinary"))
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        logging.warning("MNIST V2 intake unavailable: %s", exc)


def video_pair(folder, selection, split, timing, checks, variant, label):
    rows = []
    for method in METHODS:
        c = Artifact(folder / f"{method}-config.json").json()
        m = Artifact(folder / f"{method}-manifest.json").json()
        validate_manifest(c, m)
        checkpoint = folder / f"{method}.pt"
        report = Artifact(folder / f"{method}-{split}.json").json()
        if (not checkpoint.is_file() or c["method"] != method
                or report["source"] != selection["selected"][method]
                or report["source"]["run"] != m["run_id"] or report["metrics"]["split"] != split):
            raise ValueError("KTH selection, checkpoint or evaluation metadata is inconsistent.")
        rows.append(Model(f"{variant}-{method}-{m['run_id'][:12]}-{selection['global_step']}",
                          "video", variant, label, Artifact(checkpoint, checksum=checks[method]),
                          c, m, selection["global_step"], report, split, ("ema", "ordinary"), timing))
    return rows


def returned_video(folder, record):
    checks = Artifact(folder / "sha256.json", checksum=record["index_sha256"]).json()
    def item(name):
        return Artifact(folder / name, checksum=checks[name])
    choice = item("validation-selection.json").json()
    if choice["global_step"] != record["inference_step"]:
        raise ValueError("Recorded KTH validation choice changed")
    models = []
    for method in METHODS:
        selected = choice["selected"][method]
        run = selected["run"]
        c, m = item(f"{run}/config.json").json(), item(f"{run}/manifest.json").json()
        report = item(f"validation-{method}.json").json()
        validate_manifest(c, m)
        if (c["method"] != method or report["source"] != selected or
                c["offset"] + selected["step"] != choice["global_step"] or m["run_id"] != run):
            raise ValueError("Inconsistent production KTH selection")
        models.append(Model(f"kth-production-{method}-{run[:12]}", "video", "kth-production",
                            "KTH V2 · 90k validation", item(method + ".pt"), c, m,
                            choice["global_step"], report, "validation", ("ema", "ordinary"), (25, 2)))
    return models


def video(root):
    base = root / KTH / "pilots/resize-groups"
    if base.is_dir():
        try:
            selection = Artifact(base / "selection.json").json()
            # The frozen V2 pilot uses the 25 fps KTH source with stride 2.
            yield from video_pair(base, selection, "validation", (25, 2), KTH_PILOT_SHA,
                                  "kth-v2-pilot", "KTH V2 · Development pilot")
        except (OSError, ValueError, KeyError) as exc:
            logging.warning("KTH development pair unavailable: %s", exc)
    catalog = root / "models/catalog.json"
    if catalog.is_file():
        record = Artifact(catalog).json()["video"]
        folder = root / record["bundle"]
        if folder.is_dir():
            yield from returned_video(folder, record)
    for path in sorted((root / IMPORTS).glob("*/receipt.json")):
        try:
            receipt = Artifact(path).json()
            for name, checksum in receipt["files"].items():
                if Path(name).name != name or sha(path.parent / name) != checksum:
                    raise ValueError("Registered video files failed integrity checks.")
            fingerprint = receipt["archive_sha256"][:12]
            label = f"KTH V2 · Production · {receipt['split']} · {receipt['selection']['global_step']:,} updates"
            yield from video_pair(path.parent, receipt["selection"], receipt["split"],
                                  tuple(receipt["timing"]), receipt["portable_sha256"],
                                  f"kth-v2-{fingerprint}", label)
        except (OSError, ValueError, KeyError) as exc:
            logging.warning("Registered KTH pair unavailable: %s", exc)


def local_pairs(root):
    for path in sorted((root / "models/registered").glob("*.json")):
        try:
            receipt = Artifact(path).json()
            archive = root / receipt["archive"]
            checksum = receipt["sha256"]
            if sha(archive) != checksum:
                raise ValueError("Registered local archive changed")
            with ZipFile(archive) as z:
                pair = json.loads(z.read("pair.json"))
                kind, split = pair["kind"], pair["split"]
                step = pair["selection"]["global_step"]
                if (path.stem != checksum or kind != receipt["kind"] or step != receipt["step"]
                        or split not in ("test", "validation") or (split == "test" and
                        (pair["seal"]["selected"] != pair["selection"]["selected"]
                         or pair["seal"]["global_step"] != step or pair["seal"]["budget"] != pair["budget"]))):
                    raise ValueError("Registered selection or seal mismatch")
                variant = "local-" + checksum[:16]
                title = "MNIST" if kind == "image" else "KTH"
                label = f"{title} V2 · {step:,} {split}"
                models = []
                for method in METHODS:
                    metadata = pair["methods"][method]
                    report = json.loads(z.read(method+"-report.json"))
                    if (metadata["config"]["method"] != method or
                            report.get("metrics", report)["split"] != split or
                            (kind == "video" and report["source"] != pair["selection"]["selected"][method])):
                        raise ValueError("Registered evaluation differs from the recorded selection")
                    models.append(Model(f"{variant}-{method}", kind, variant, label,
                                Artifact(archive, method+".pt", checksum), metadata["config"],
                                metadata["manifest"], step, report, split, ("ema","ordinary"),
                                (25,2) if kind=="video" else (), pair["budget"]))
                yield from models
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
            logging.warning("Local registration unavailable: %s", exc)


def discover(root=ROOT):
    models = {}
    for discovery in (synthetic, mnist, video, local_pairs):
        try:
            for model in discovery(root):
                models[model.id] = model
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            logging.warning("%s catalog unavailable: %s", discovery.__name__, exc)
    return models
