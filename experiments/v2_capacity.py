"""Bounded capacity test, using six training latents optimized together with the decoder."""
import argparse
from time import perf_counter
import torch
from torch import nn
from experiments.configuration import ROOT
from experiments.registry import save, sha
from src.kth.data import CACHE, Clips, prepare
from src.kth.evaluation import gif
from src.mnist.task import check_device
from src.visual_v2.resize import VideoGenerator


def run(device):
    check_device(device)
    prepare()
    data = Clips(64)
    out = ROOT/"results/m5-v2/capacity-resize"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(402)
    torch.set_num_threads(2)
    def stratified(split, subjects):
        return [next(i for i, r in enumerate(data.meta) if r["split"] == split and
                     r["action"] == a and r["person"] == s and r["scenario"] == 1+a%4)
                for a,s in enumerate(subjects)]
    ids = stratified("train", [11,12,13,14,15,16])
    valid = stratified("validation", [19,20,21,23,24,25])
    target = data.pixels(ids).to(device)
    gif(out/"real-validation.gif", data.pixels(valid), 2)
    gif(out/"real-train.gif", target.cpu(), 2)
    model = VideoGenerator().to(device)
    latents = nn.Parameter(torch.randn(6, 128, device=device))
    optimizer = torch.optim.Adam([*model.parameters(), latents], lr=.002)
    # Emphasize detail on active subjects with a symmetric row-contrast proxy.
    weight = 1+8*(target-target.median(-1, keepdim=True).values).abs().clamp(max=.5)
    history = []
    start = perf_counter()
    for step in range(401):
        pred = model(latents)
        residual = pred-target
        loss = (weight*residual.abs()).mean()+.7*residual.diff(dim=1).abs().mean()+.4*residual.diff(dim=3).abs().mean()
        if step in (0,100,200,400):
            history.append(dict(step=step, mae=float(residual.detach().abs().mean()),
                                motion_mae=float(residual.detach().diff(dim=1).abs().mean())))
            gif(out/f"reconstruction-{step:04d}.gif", pred.detach().cpu(), 2)
        if step < 400:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    save(out/"record.json", dict(kind="shared-weights-and-six-fitted-latents", device=device, seed=402,
         steps=400, seconds=perf_counter()-start, train=ids, validation_gallery=valid, history=history,
         model_sha=sha(ROOT/"src/visual_v2/models.py"), cache=sha(CACHE/"prepared.json")))
    print(history, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps", choices=("mps","cpu"))
    run(p.parse_args().device)
