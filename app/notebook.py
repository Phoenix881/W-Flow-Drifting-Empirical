"""Generate a small offline notebook demonstration using the demo Python runtime."""
import argparse
import json

import torch

from app.catalog import discover
from app.inference import Inference, validate_request
from app.readers import Readers
from app.rendering import images, scatter, video


def demonstration(seed):
    torch.set_num_threads(2)
    catalog = discover()
    engine, readers = Inference(catalog), Readers(catalog)
    result = {}
    for lab, n in (("synthetic", 1024), ("image", 16), ("video", 4)):
        pair = [m for m in catalog.values() if m.lab == lab and (m.preferred or (
            lab == "synthetic" and m.step == 9000 and m.config["dimension"] == 2
            and m.config["minority_mass"] == .01 and m.config["batch"] == 64 and m.config["seed_id"] == 11))]
        if len(pair) != 2:
            result[lab] = {"unavailable": "Install the documented matched checkpoint pair."}
            continue
        weights = "ordinary" if lab == "synthetic" else "ema"
        validate_request(dict(ids=[m.id for m in pair], seed=seed, count=n, weights=weights, device="cpu"), catalog)
        samples, rows = [], []
        for m in pair:
            x, stats = engine.generate(m, seed, n, weights)
            row = dict(method=m.config["method"], step=m.step, run=m.manifest["run_id"], **stats)
            rows.append(row)
            if lab == "synthetic":
                samples.append((row["method"], x))
            else:
                row["predictions"] = readers.classify(lab, x)
                row["media"] = images(x)["image"] if lab == "image" else video(x, *m.timing)["gif"]
        result[lab] = dict(count=n, seed=seed, weights=weights, rows=rows)
        if samples:
            result[lab]["plot"] = scatter(pair[0], samples, n, seed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4226)
    print(json.dumps(demonstration(parser.parse_args().seed), allow_nan=False))
