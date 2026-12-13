"""Offline matched comparison from committed validation rows and final reports."""
import json

from experiments.configuration import digest, read
from experiments.registry import atomic, save


def compare(root, jobs):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    series, reports = {}, {}
    for job in jobs:
        folder = root/job.id
        method = job.config["method"]
        reports[method] = read(folder/"report.json")
        elapsed, curve = {}, []
        for line in (folder/"metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "train":
                elapsed[row["step"]] = row["active_wall_seconds"]
            elif row["kind"] == "evaluation":
                curve.append(dict(step=row["step"],active_wall_seconds=elapsed[row["step"]],
                                  training_seconds=row["training_seconds"],split=row["split"],
                                  n=row["n"],feature_frechet=row["feature_frechet"],
                                  tv=row["generated"]["tv_to_target"]))
        series[method] = curve
    # Compare the latest scored checkpoint at or before the shorter active-time budget.
    budget = min(curve[-1]["active_wall_seconds"] for curve in series.values())
    common = {k:next((r for r in reversed(curve) if r["active_wall_seconds"]<=budget),None)
              for k,curve in series.items()}
    stem = "comparison-"+digest([j.id for j in jobs])[:16]
    summary = root/(stem+".json")
    figure = root/(stem+".png")
    save(summary,dict(ids=[j.id for j in jobs],validation=series,common_active_seconds=budget,
                      at_common_active_seconds=common))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    for i,(method,r) in enumerate(reports.items()):
        mass = r["result"]["generated"]["mass"]
        xs = [d+(i-.5)*.35 for d in range(10)]
        ax.bar(xs,mass,width=.35,label=method)
        curve = series[method]
        bx.plot([a["step"] for a in curve],[a["feature_frechet"] for a in curve],marker=".",label=method)
    ax.axhline(.1,color="black",linestyle=":",label="target")
    ax.set(xlabel="Predicted digit",ylabel="Fraction of all generated images",xticks=range(10))
    ax.legend(fontsize=8)
    bx.set(xlabel="Generator updates",ylabel="Validation feature Fréchet distance")
    bx.legend(fontsize=8)
    atomic(figure,lambda f:fig.savefig(f,format="png",dpi=150))
    plt.close(fig)
    return summary,figure
