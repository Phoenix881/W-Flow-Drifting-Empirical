"""Browser views over frozen CSV, JSON and figure files."""
import logging
from pathlib import Path
from statistics import mean, stdev

from experiments.configuration import ROOT, read
from experiments.registry import sha
from app.catalog import M3, M4, METHODS, table

M6 = Path("results/m6")

FIGURES = (
    ("01-distributions", "Generated and reference distributions"),
    ("02-imbalance", "Recovery and fidelity across minority priors"),
    ("03-dimensions", "Informative and nuisance coordinates"),
    ("04-learning", "Learning curves by updates and training time"),
    ("05-restricted-batches", "Batch size and minority visibility"),
    ("06-individual-rare-modes", "Recovery of the two designated minority modes"),
)


def source_files(root=ROOT):
    files = {name: M3 / f"figures/{name}.png" for name, _ in FIGURES}
    for name in ("runs", "summary", "budgets", "budget-summary", "nuisance",
                 "transport", "interaction", "interaction-summary", "mode-summary", "provenance"):
        files[name] = M3 / f"tables/{name}.csv"
    files["fixed-probe"] = M3 / "convergence-review/fixed-probe.csv"
    files["production-probe"] = M3 / "production-review/fixed-probe.csv"
    for method in METHODS:
        files[f"mnist-{method}"] = M6 / f"figures/mnist-95000-{method}.png"
        files[f"kth-{method}"] = M6 / f"figures/kth-90000-{method}.gif"
        files[f"kth-test-{method}"] = M6 / f"kth-test/{method}-report.json"
    files["costs"] = M6 / "evidence.json"
    files["timings"] = M6 / "inference.json"
    return {name: root / path for name, path in files.items() if (root / path).is_file()}


def integrated(root):
    """The dashboard is independent of live checkpoint availability."""
    checks = {}
    for manifest in (M6 / "SHA256SUMS", M6 / "kth-test/SHA256SUMS"):
        if (root / manifest).is_file():
            for line in (root / manifest).read_text().splitlines():
                checksum, name = line.split("  ", 1)
                checks[Path(name)] = checksum

    def verified(path):
        if sha(root / path) != checks[path]:
            raise ValueError(f"Frozen report changed: {path}")
        return read(root / path)

    costs = verified(M6 / "evidence.json")
    timing = verified(M6 / "inference.json")
    reports = M6 / "reports"
    images, videos = [], []
    for step, split in ((6000, "test"), (20000, "test"), (95000, "validation"), (95000, "test")):
        for method in METHODS:
            if step == 6000:
                run = costs["mnist"]["methods"][method]["runs"][0]
                r = verified(M4 / run / "report.json")["result"]
            else:
                r = verified(reports / f"mnist-{step}-{split}-{method}.json")
            if r["split"] != split:
                raise ValueError("Inconsistent MNIST split")
            images.append(dict(label="M4" if step == 6000 else "V2", method=method,
                               step=step, split=split, frozen=r))
    selected = costs["kth_v2"]["selected"]
    pair = costs["kth_v2"]["candidates"][str(selected)]
    for split in ("validation", "test"):
        if split == "test":
            if not (root / M6 / "kth-test/SHA256SUMS").is_file():
                continue
            seal = verified(M6 / "kth-test/official.json")
            if (seal["global_step"] != selected or seal["budget"] != 100000 or
                    any(seal["selected"][m]["sha256"] != pair[m]["sha256"] for m in METHODS)):
                raise ValueError("KTH seal differs from the validation choice")
        for method in METHODS:
            path = (M6 / f"kth-test/{method}-report.json" if split == "test" else
                    reports / f"kth-{selected}-validation-{method}.json")
            r = verified(path)
            if (r["source"]["sha256"] != pair[method]["sha256"] or r["metrics"]["split"] != split
                    or r["metrics"]["real_counts"] != [40]*6 or r["metrics"]["n"] != 240):
                raise ValueError("KTH report differs from the selected pair")
            videos.append(dict(method=method, step=selected, split=split, frozen=r))
    return dict(costs=costs, timing=timing, images=images, videos=videos,
                evaluator=verified(reports / "kth-evaluator.json")["validation"])


def dashboard(root=ROOT):
    base = root / M3 / "tables"
    sources = source_files(root)
    def rows(name):
        path = base / f"{name}.csv"
        return table(path) if path.is_file() else []

    endpoint = [r for r in rows("runs") if r["suite"] == "m3-core"]
    summaries = rows("summary")
    interaction = [r for r in rows("interaction") if r["metric"] == "gate_recovery"]
    contrasts = []
    for method in sorted({r["method"] for r in interaction}):
        for prior, column in ((.25, "balanced_B32_minus_B64"), (.01, "severe_B32_minus_B64")):
            values = [float(r[column]) for r in interaction if r["method"] == method and r[column]]
            if values:
                contrasts.append(dict(method=method, target=prior, mean=mean(values),
                                      sd=stdev(values) if len(values) > 1 else None, seeds=len(values)))
    try:
        visual = integrated(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.warning("M6 reports unavailable: %s", exc)
        visual = None
    return dict(
        visual=visual,
        figures=[dict(id=name, title=title) for name, title in FIGURES if name in sources],
        tables=[name for name, path in sources.items() if path.suffix == ".csv"],
        runs=len(endpoint),
        pairs=len({(r["dimension"], r["batch"], r["target"], r["seed"]) for r in endpoint}),
        seeds=sorted({int(r["seed"]) for r in endpoint}),
        lattice=sorted({(int(r["dimension"]), int(r["batch"]), float(r["target"])) for r in endpoint}),
        summaries=summaries,
        batches=[{k:r[k] for k in ("id", "target", "batch", "seed", "method", "missing_both",
                                     "expected_missing_both", "gate_recovery")}
                 for r in endpoint if r["dimension"] == "2" and r["target"] in ("0.25", "0.01")],
        budgets=rows("budgets"),
        nuisance=[r for r in rows("nuisance") if r["suite"] == "m3-core"],
        convergence=table(sources["production-probe"]) if "production-probe" in sources else [],
        interaction=contrasts,
    )


def representative_target(root=ROOT):
    path = root / M3 / "tables/gallery.csv"
    if not path.is_file():
        return []
    return [[float(row["x"]), float(row["y"])] for row in table(path)
            if row["source"] == "reference" and row["method"] == "wflow"
            and row["target"] == "0.25" and int(row["index"]) < 768]
