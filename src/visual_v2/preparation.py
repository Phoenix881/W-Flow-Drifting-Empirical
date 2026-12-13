"""Train-only feature and evaluation networks with deterministic per-step sampling."""
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.configuration import digest, read
from experiments.registry import atomic, lock, save, sha
from src.kth.evaluation import rng
from src.visual_v2.models import ActionNet


def store(path, obj):
    atomic(path, lambda file: torch.save(obj, file))


def augment(x, random):
    # All parameters shared within each clip. Replicate padding avoids wraparound.
    if torch.rand((), generator=random) < .5:
        x = x.flip(-1)
    dy, dx = torch.randint(0, 7, (2,), generator=random).tolist()
    active = F.pad(x[:, :, 8:-8], (3, 3, 3, 3), mode="replicate")[:, :, dy:dy+48, dx:dx+64]
    gain = .7 + .6*torch.rand(len(x), 1, 1, 1, generator=random)
    shift = .18*(torch.rand(len(x), 1, 1, 1, generator=random)-.5)
    return F.pad((active*gain+shift).clamp(0, 1), (0, 0, 8, 8))


@torch.no_grad()
def validate(net, data, device):
    ids, labels = data.draw("validation", 480, rng(721), balanced=True)
    result = {}
    for mode in ("ordered", "repeated", "shuffled", "brightness", "translated"):
        preds = []
        for batch in ids.split(16):
            x = data.pixels(batch)
            if mode == "repeated":
                x = x[:, :1].expand_as(x)
            elif mode == "shuffled":
                x = x[:, torch.randperm(16, generator=rng(725))]
            elif mode == "brightness":
                x = F.pad((.8*x[:, :, 8:-8]+.16).clamp(0, 1), (0, 0, 8, 8))
            elif mode == "translated":
                x = F.pad(x, (4, 0, 0, 0), mode="replicate")[:, :, :, :64]
            preds.append(net(x.to(device)).softmax(1).cpu())
        prob = torch.cat(preds)
        confusion = (6*labels+prob.argmax(1)).bincount(minlength=36).reshape(6, 6)
        recall = confusion.diag()/confusion.sum(1)
        correct = int(confusion.diag().sum())
        result[mode] = dict(n=len(ids), accuracy=correct/len(ids), recall=recall.tolist(),
                            confusion=confusion.tolist(), mean_confidence=float(prob.amax(1).mean()),
                            nll=float(F.nll_loss(prob.clamp_min(1e-9).log(), labels)))
    return result


def prepare_networks(data, root, settings, device, dataset_hash):
    versions = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("models.py"))}
    nets, records = {}, {}
    for name, width, seed in (("encoder", 16, 1821), ("evaluator", 20, 1987)):
        steps = settings[name+"_steps"]
        recipe = dict(role=name, width=width, seed=seed, steps=steps, data=dataset_hash, device=device,
                      batch=settings["encoder_batch"], lr=settings["encoder_lr"], source=versions)
        folder = root/(name+"-"+digest(recipe)[:16])
        with lock(folder):
            torch.manual_seed(seed)
            net = ActionNet(width).to(device)
            if not (folder/"record.json").exists():
                opt = torch.optim.AdamW(net.parameters(), lr=recipe["lr"], weight_decay=.001)
                start = perf_counter()
                saved = folder/"latest.pt"
                last, seconds = 0, 0.
                if saved.exists():
                    cp = torch.load(saved, weights_only=True, map_location="cpu")
                    net.load_state_dict(cp["weights"])
                    opt.load_state_dict(cp["optimizer"])
                    last, seconds = cp["step"], cp["seconds"]
                for step in range(last+1, steps+1):
                    random = rng(seed*100000+step)
                    ids, labels = data.draw("train", recipe["batch"], random)
                    x = augment(data.pixels(ids), random).to(device)
                    loss = F.cross_entropy(net(x), labels.to(device))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if step % 100 == 0 or step == steps:
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite action-recognition loss")
                        store(saved, dict(weights=net.state_dict(), optimizer=opt.state_dict(), step=step,
                                          seconds=seconds+perf_counter()-start))
                train_time = seconds+perf_counter()-start
                metrics = validate(net.eval(), data, device)
                store(folder/"weights.pt", net.cpu().state_dict())
                save(folder/"record.json", dict(recipe=recipe, training_s=train_time, validation=metrics,
                                               weights_sha256=sha(folder/"weights.pt")))
            record = read(folder/"record.json")
            if record["recipe"] != recipe or sha(folder/"weights.pt") != record["weights_sha256"]:
                raise ValueError("Incompatible supervised network in "+str(folder))
            net.load_state_dict(torch.load(folder/"weights.pt", weights_only=True, map_location="cpu"))
            nets[name] = net.to(device).eval().requires_grad_(False)
            records[name] = (record, folder)
    return nets, records
