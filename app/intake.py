"""Register an audited KTH V2 production ZIP without extracting the training tree."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from app.catalog import METHODS, IMPORTS, KTH, validate_manifest
from experiments.configuration import ROOT, digest, read
from experiments.kth_v2 import sources
from experiments.kth_recovery import LEGACY_SOURCE, ORIGIN
from experiments.registry import lock, save, sha
from experiments.v2_kit import audit


def describe(bundle, expected_source, expected_data, settings):
    def record(name):
        return json.loads(bundle.read(name))

    checks = record("sha256.json")
    selection = record("validation-selection.json")
    prepared = "dataset/prepared.json"
    if checks[prepared] != expected_data:
        raise ValueError("KTH preprocessing differs from the approved kit.")
    data = record(prepared)
    if set(selection["selected"]) != set(METHODS):
        raise ValueError("KTH archive must contain both methods.")
    split = "test" if "test-freeze.json" in checks else "validation"
    if split == "test":
        freeze = record("test-freeze.json")
        if freeze["global_step"] != selection["global_step"] or freeze["selected"] != selection["selected"]:
            raise ValueError("Official test seal does not match the validation selection.")
    files = {}
    configs = []
    for method in METHODS:
        chosen = selection["selected"][method]
        run = chosen["run"]
        c, m = record(f"{run}/config.json"), record(f"{run}/manifest.json")
        validate_manifest(c, m)
        if (m["run_id"] != run or c["method"] != method or c["dataset"] != "kth6-v2"
                or c["phase"] != "production" or c["version"] != settings["version"]
                or c["representation"] != "groups" or c["seed_id"] != settings["production_seed"]
                or c["batch"] != settings["batch"] or (c["size"], c["frames"], c["latent_dim"]) != (64, 16, 128)
                or c["target"] not in settings["budgets"] or c["prepared_sha256"] != expected_data
                or c["offset"] + chosen["step"] != selection["global_step"]
                or chosen["step"] not in c["retained_steps"]
                or chosen["sha256"] != checks[f"{run}/step-{chosen['step']}.pt"]):
            raise ValueError("KTH weights differ from the approved production configuration or source.")
        source = m["source"]["files"]
        revision = digest(source)
        legacy = revision == LEGACY_SOURCE
        if (c["source_revision"] != revision or m["source"]["revision"] != revision
                or (not legacy and source != expected_source)
                or c.get("sinkhorn_policy") != (None if legacy else settings["sinkhorn_policy"])
                or ("recovery_origin" in c and (legacy or c["recovery_origin"] != ORIGIN))):
            raise ValueError("Unapproved KTH solver, lineage or source snapshot.")
        for setting in ("weights","lr","warmup","epsilon_ratio","iterations","ema_decay"):
            if c[setting] != settings[setting]:
                raise ValueError("Unapproved KTH production setting: " + setting)
        for role in ("encoder", "evaluator"):
            if c["assets"][role] != checks[f"assets/{role}/weights.pt"]:
                raise ValueError("KTH training feature or evaluator fingerprint differs.")
        for path, checksum in source.items():
            if checks["code/" + path] != checksum:
                raise ValueError("KTH archived source fingerprint differs: " + path)
        report_name = f"{split}-{method}.json"
        report = record(report_name)
        if report["source"] != chosen or report["metrics"]["split"] != split or report["metrics"]["n"] != c["report_samples"]:
            raise ValueError("KTH report differs from the selected checkpoint or evaluation protocol.")
        files.update({f"{method}.pt":f"{method}.pt", f"{method}-{split}.json":report_name,
                      f"{method}-config.json":f"{run}/config.json", f"{method}-manifest.json":f"{run}/manifest.json"})
        configs.append(c)
    shared = ("target", "offset", "seed_id", "batch", "assets", "rng_seeds", "group_scales",
              "source_revision", "sinkhorn_policy", "recovery_origin")
    if any(configs[0].get(key) != configs[1].get(key) for key in shared):
        raise ValueError("KTH production methods are unmatched.")
    return files, selection, split, (data["fps"], data["stride"])


def register(path, expected_sha, root=ROOT):
    checksum = sha(path)
    if checksum != expected_sha.lower():
        raise ValueError("The returned ZIP does not match the sender's SHA-256.")
    with ZipFile(path) as bundle:
        files, selection, split, timing = describe(
            bundle, sources(), read(root / KTH / "kit-verification.json")["decoded_cache_sha256"],
            read(root / "configs/kth-v2.json"))
        receipt = audit(path)
        if receipt["archive_sha256"] != expected_sha.lower():
            raise ValueError("Archive changed during audit.")
        index = json.loads(bundle.read("sha256.json"))
        destination = root / IMPORTS / checksum
        with lock(destination.parent):
            if destination.exists():
                current = read(destination / "receipt.json")
                if (current["archive_sha256"] != checksum or set(current["files"]) != set(files)
                        or any(sha(destination / k) != index[v] for k, v in files.items())):
                    raise ValueError("An existing registration has failed integrity checks.")
                return destination, current
            with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
                dirpath = Path(tmp) / "verified"
                dirpath.mkdir()
                frozen = {}
                for output, member in files.items():
                    payload = bundle.read(member)
                    frozen[output] = hashlib.sha256(payload).hexdigest()
                    if frozen[output] != index[member]:
                        raise ValueError("Archive changed during registration.")
                    (dirpath / output).write_bytes(payload)
                receipt.update(files=frozen, selection=selection, split=split, timing=timing,
                               portable_sha256={method:frozen[f"{method}.pt"] for method in METHODS})
                save(dirpath / "receipt.json", receipt)
                dirpath.rename(destination)
    return destination, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True, help="SHA-256 printed on the training machine")
    args = parser.parse_args()
    try:
        path, receipt = register(args.archive, args.sha256)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"KTH registration failed: {exc}\n")
    print(f"Registered {receipt['split']} checkpoint pair at {receipt['selection']['global_step']} updates in {path}.")


if __name__ == "__main__":
    main()
