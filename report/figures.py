"""Layout of frozen report panels. Run from any directory. No model dependencies."""
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
OUT.mkdir(exist_ok=True)
M3 = ROOT / "results/m3"
M6 = ROOT / "results/m6"
METHODS = [("wflow", "W-Flow", "#116b78", "o"), ("drifting", "Drifting", "#ae502a", "s")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .55, "axes.edgecolor": "#75828a", "pdf.fonttype": 42,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelpad": 1})


def rows(name):
    path = M3 / "tables" / (name + ".csv")
    expected = json.loads((M3 / "figures/provenance.json").read_text())["inputs"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[name]
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["suite"] == "m3-core"
                and r["dimension"] == "2" and r["batch"] == "64"]


def finish(fig, name):
    fig.savefig(OUT / (name + ".pdf"), dpi=360, metadata={"CreationDate": None})
    plt.close(fig)


def ring():
    data = rows("gallery")
    fig, axes = plt.subplots(2, 3, figsize=(3.42, 2.28))
    fig.subplots_adjust(.078, .025, .99, .897, .02, .025)
    arrays = np.array([[float(r[k]) for k in ("x", "y")] for r in data])
    lim = 7.9
    outside = arrays[(np.abs(arrays) > lim).any(axis=1)]
    assert outside.shape == (1, 2) and np.allclose(outside[0], [-7.20, -12.07], atol=.005)
    for i, prior in enumerate(["0.25", "0.01"]):
        for j, (method, title, color, _) in enumerate([("wflow", "Target", "#414754", "")] + METHODS):
            ax = axes[i, j]
            pts = arrays[[r["source"] == ("generated" if j else "reference") and
                          r["method"] == method and r["target"] == prior for r in data]]
            assert len(pts) == 2048
            ax.scatter(*pts.T, s=.92, alpha=.45, linewidths=0, color=color, rasterized=True)
            if (pts[:, 1] < -lim).any():
                ax.scatter(outside[0, 0], -lim+.45, marker="v", color=color, s=9)
            for k, a in enumerate(np.arange(8) * np.pi/4):
                ax.add_patch(Circle((4*np.cos(a), 4*np.sin(a)), .35*np.sqrt(-2*np.log(.01)),
                                    fill=False, edgecolor="#982262" if k>=6 else "#949aa2",
                                    lw=.75 if k>=6 else .4, linestyle="-" if k>=6 else "--"))
            ax.set(xlim=(-lim,lim), ylim=(-lim,lim), aspect="equal", xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(title, color=color, fontsize=8.6, weight="bold", pad=1)
            if j == 0:
                ax.set_ylabel(["25%", "1%"][i])
    finish(fig, "ring")


def curves():
    for name in ("recovery", "learning"):
        learning = name == "learning"
        data = rows("learning" if learning else "runs")
        fig, axes = plt.subplots(1, 2, figsize=(3.42, 1.49))
        fig.subplots_adjust(.1, .255, .979, .83, .31)
        for j, ax in enumerate(axes):
            ax.grid(axis="y", color="#dce2e4", lw=.5)
            ax.set_axisbelow(True)
            for m, title, color, marker in METHODS:
                group = [r for r in data if r["method"] == m]
                if learning:
                    key = ("step","training_seconds")[j]
                    for seed in ("11","22","33"):
                        series = sorted((float(r[key]),float(r["sw1"])) for r in group
                                        if r["seed"] == seed and r["target"] == "0.01" and r["n"] == "4096")
                        assert len(series) == 18
                        ax.plot(*zip(*series), color=color, alpha=.85, lw=.75,
                                linestyle="--" if m=="drifting" else "-")
                    ax.set_xscale("log")
                    ticks = [.1,1,10] if j else [100,1000,8000]
                    ax.set_xticks(ticks, [".1","1","10"] if j else ["100","1k","8k"])
                    ax.set_xlabel(("Updates","Training seconds")[j])
                else:
                    k = ("recovery","gate_recovery")[j]
                    y = np.array([[float(r[k]) for r in sorted(group, key=lambda r: r["seed"])
                                   if float(r["target"]) == prior]
                                  for prior in [.25,.05,.01,.001]])
                    assert y.shape == (4,3)
                    x = np.arange(4) + (-.105 if m=="wflow" else .105)
                    ax.plot(x, y.mean(1), color=color, lw=.9)
                    for offset, values in zip([-.06,0,.06], y.T):
                        ax.plot(x+offset, values, color=color, marker=marker, ms=2.7,
                                linestyle="none", markeredgewidth=.3, markeredgecolor="white")
                    ax.set_xticks(range(4), ["25","5","1","0.1"])
                    ax.set_xlabel("Minority prior (%)")
                    ax.set_ylim(-.08, 1.12 if j else 2.22)
                    ax.set_xlim(-.35,3.35)
            if not learning:
                ax.axhline(1, color="#6a7172", lw=.6, ls="--")
            else:
                ax.set_ylim(0,max(i.get_ylim()[1] for i in axes))
            ax.set_title("Sliced W1" if learning else ["Raw recovery","Gated recovery"][j], fontsize=8.5, pad=3)
        if learning:
            axes[0].set_ylim(axes[1].get_ylim())
        finish(fig, name)


def actions():
    """Use the independent CNN's top-class votes, including low confidence clips."""
    folder = M6 / "kth-test"
    hashes = dict(line.split("  ", 1)[::-1] for line in
                  (folder / "SHA256SUMS").read_text().splitlines())

    def verified(name):
        path = folder / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Unexpected test report digest for {name}")
        return json.loads(raw)

    selected = verified("official.json")
    assert selected["global_step"] == 90000 and selected["budget"] == 100000
    # Same class order as src.kth.data.ACTIONS.
    labels = ["Boxing", "Hand\nclapping", "Hand\nwaving", "Jogging", "Running", "Walking"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(3.42, 1.48))
    fig.subplots_adjust(.152, .215, .995, .84)
    for dx, (method, title, color, _) in zip((-.19, .19), METHODS):
        report = verified(f"{method}-report.json")
        assert report["source"]["sha256"] == selected["selected"][method]["sha256"]
        metrics = report["metrics"]
        assert metrics["split"] == "test" and metrics["n"] == 240
        assert metrics["real_counts"] == [40]*6
        votes = np.array(metrics["learned"]["counts"])
        assert votes.shape == (6,) and votes.sum() == 240
        p = votes / metrics["n"]
        assert abs(np.abs(p - 1/6).sum()/2 - metrics["learned"]["tv"]) < 1e-7
        ax.bar(x+dx, 100*p, width=.36, color=color, label=title)
        for position, count in zip(x+dx, votes):
            ax.text(position, 2.1, str(count), ha="center", va="bottom",
                    color="white", fontsize=7.3, weight="bold")
    ax.axhline(100/6, lw=.85, color="#30363b", ls="--", label="Uniform")
    ax.set(ylim=(0, 32), xlim=(-.53, 5.53), ylabel="Probability (%)", yticks=[0,10,20,30])
    ax.set_xticks(x, labels, fontsize=7.3)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.46,1.02),
              borderaxespad=0, frameon=False, handlelength=1.3,
              handletextpad=.4, columnspacing=1.1, fontsize=7.7)
    finish(fig, "actions")


def galleries():
    for m, *_ in METHODS:
        copyfile(M6 / f"figures/mnist-95000-{m}.png", OUT / f"digits-{m}.png")
        with Image.open(M6 / f"figures/kth-90000-{m}.gif") as grid:
            assert grid.size == (512,256) and grid.n_frames == 16
            panel = Image.new("RGB", (5*130-2, 2*130-2), "white")
            for j, t in enumerate([0,4,8,12,15]):
                grid.seek(t)
                for i in range(2):
                    frame = grid.crop((128*i,0,128*(i+1),128))
                    panel.paste(frame.convert("RGB"), (130*j,130*i))
            panel.save(OUT / f"clips-{m}.png")


if __name__ == "__main__":
    ring()
    curves()
    actions()
    galleries()
