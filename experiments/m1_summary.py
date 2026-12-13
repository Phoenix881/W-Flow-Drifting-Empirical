"""Build the M1 measurement tables from recorded outputs, without training."""

import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def table(headings, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headings, ["---"] * len(headings), *rows])


def budget_figure(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(8, 5.4), sharex=True, sharey=True, layout="constrained")
    for row, method in enumerate(("wflow", "drifting")):
        with np.load(root / "budget" / method / "samples.npz") as saved:
            for col, step in enumerate((1500, 3000, 4500)):
                ax = axes[row, col]
                ax.scatter(*saved[f"step_{step}"][:1024].T, s=2, linewidths=0, alpha=.45)
                ax.set_aspect("equal")
                if not row:
                    ax.set_title(f"{step:,} updates")
            axes[row, 0].set_ylabel(("W-Flow", "Drifting")[row])
    fig.savefig(root / "budget.png", dpi=160)
    plt.close(fig)


def report(root):
    pilot_rows = []
    for folder in sorted((root / "pilots").glob("*/config.json")):
        config = read(folder)
        record = read(folder.with_name("metrics.json"))
        if record["status"] != "completed" or record["run_id"] != config["run_id"]:
            raise ValueError(f"Incomplete or mismatched pilot at {folder}")
        initial, final = record["checkpoints"][0], record["checkpoints"][-1]
        control = record["real_control"]
        minority = "—" if config["target"] == "gaussian" else f"{100*sum(final['mass'][-2:]):.2f}%"
        pilot_rows.append([config["target"], config["method"], f"{initial['sliced_w1']:.3f}",
                           f"{final['sliced_w1']:.3f}", f"{control['sliced_w1']:.3f}", f"{final['tv']:.3f}",
                           minority, f"{100*final['rejected']:.1f}%", f"{final['training_s']:.2f}"])
    budget_rows = []
    for folder in sorted((root / "budget").glob("*/metrics.json")):
        record = read(folder)
        if record["status"] != "completed":
            raise ValueError(f"Incomplete budget pilot at {folder}")
        for row in record["checkpoints"]:
            budget_rows.append([folder.parent.name, row["step"], f"{row['sliced_w1']:.3f}", f"{row['tv']:.3f}",
                                f"{100*row['rejected']:.1f}%", f"{row['training_s']:.1f}"])
    bench_rows, sustained_rows, marginal_rows = [], [], []
    for device in ("cpu", "mps"):
        data = read(root / f"bench-{device}" / "benchmark.json")
        if data["status"] != "completed":
            raise ValueError(f"Incomplete {device} benchmark")
        for row in data["cases"]:
            windows = row["windows"]
            maps = row.get("two_maps_ms")
            bench_rows.append([device, row["method"], row["batch"], row["dimension"], row["iterations"] or "—",
                               row["width"], row["parameters"], f"{row['median_step_ms']:.2f}",
                               f"{median(maps):.2f}" if maps else "—",
                               f"{median(w['query_per_second'] for w in windows):.0f}",
                               f"{median(row['evaluation_4096_ms']):.1f}"])
            if len(windows) == 5:
                memory = [f"{max(w[k] for w in windows)/2**20:.1f}" if k in windows[0] else "—"
                          for k in ("process_maxrss_bytes", "mps_allocator_bytes", "mps_driver_bytes")]
                sustained_rows.append([device, row["method"], " / ".join(f"{w['ms_per_step']:.2f}" for w in windows),
                                       sum(w["steps"] for w in windows), *memory])
        for setting in data["marginals"]:
            pairs = setting["pairs"]
            rows = [p["row_l1"] for p in pairs]
            marginal_rows.append([device, setting["dimension"], setting["epsilon"], setting["iterations"],
                                  f"{median(rows):.5f}", f"{max(rows):.5f}",
                                  f"{max(p['column_l1'] for p in pairs):.1e}",
                                  f"{median(p['rms_map_difference'] for p in pairs):.4f}",
                                  f"{median(p['solve_ms'] for p in pairs):.3f}"])
    sections = [
        "# M1 pilot measurements",
        "## Learning at 1,500 updates",
        "Each row uses 4,096 generated points, an equally sized independent real reference and 32 fixed projection angles. Sliced W1 is the mean 1D Wasserstein distance in data units. TV compares all nearest-center assignments to the analytic prior. Rejection uses the 99% component radius. Minority mass covers both designated modes.",
        table(["Target", "Method", "Initial W1", "Final W1", "Real–real W1", "Final TV", "Minority mass", "Rejected", "Train s"], pilot_rows),
        "![Fixed-seed pilot samples](pilots/pilots.png)",
        "## Balanced-ring budget check",
        "Each method restarted from its pilot initialization and reproduced its saved 1,500-step samples within FP32 tolerance. The later checkpoints share that training trajectory.",
        table(["Method", "Updates", "Sliced W1", "TV", "Rejected", "Train s"], budget_rows),
        "![Balanced ring at three budgets with fixed latents](budget.png)",
        "## Training and evaluation timing",
        "Medians across windows of complete updates. Query/s counts generated query particles. Each W-Flow update also draws an equally sized independent generated reference. Two maps measures the two isolated solves and projections on fixed inputs after the timed training, including synchronization. Evaluation times include 4,096 forward draws from preallocated latents, device transfers and 32 CPU projected distances, with fixed reference inputs. Initialization and file I/O are outside the windows.",
        table(["Device", "Method", "B", "Ambient d", "L", "Width", "Parameters", "Update ms", "Two maps ms", "Query/s", "Eval ms"], bench_rows),
        "## Sustained windows and memory",
        "Five consecutive windows of at least six seconds at B64, d2, width 128, after 12 warm-up steps. Each window synchronizes and checks finite losses every eight updates. RSS is the cumulative process high-water mark on macOS. MPS allocator and driver figures are the largest window-end samples. These measurements overlap and cannot be added.",
        table(["Device", "Method", "ms/update in time order", "Timed updates", "RSS MiB", "Allocator MiB", "Driver MiB"], sustained_rows),
        "## Marginal error and projection sensitivity",
        "Four fixed independent pairs of B64 samples from the 1% mixture per dimension, reused for all settings and backends. Column max is over the four column L1 errors. Map difference is RMS Euclidean distance between prescribed-mass and computed-row-mass projections on the same plan. Each solve timing is synchronized. Raw per-pair values are in each backend JSON.",
        table(["Device", "d", "ε", "L", "Row L1 median", "Row L1 max", "Column max", "Map RMS median", "One solve ms"], marginal_rows)
    ]
    budget_figure(root)
    (root / "measurements.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
