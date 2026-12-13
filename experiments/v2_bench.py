"""Short synchronized measurements on genuine transport batches, with no production updates."""
import gc
import statistics
import tempfile
from pathlib import Path

import torch
from experiments.configuration import ROOT, STREAMS, digest
from experiments.registry import save
from src.kth.evaluation import rng
from src.transport import residuals, sinkhorn_plan
from src.visual_v2.task import GeneratorTask


def benchmark(data, geom, settings, device, out):
    measurements = []
    for batch in (16,32,64):
        for method in ("wflow","drifting"):
            for lr,warmup in ([(.001,0),(.0004,100)] if batch==16 else [(.0004,100)]):
                c = dict(settings, method=method, batch=batch, device=device, offset=0, lr=lr, warmup=warmup,
                         rng_seeds={s:int(digest([608,s])[:15],16) for s in STREAMS}, diagnose_every=100)
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        task = GeneratorTask(c,data,geom,None,Path(tmp))
                        rows = [task.train(i) for i in range(1,17)]
                        times = [r["update_seconds"] for r in rows[4:]]
                        measurements.append(dict(batch=batch,method=method,lr=lr,warmup=warmup,
                            mean_s=statistics.mean(times), windows_s=[statistics.mean(times[i:i+4]) for i in (0,4,8)],
                            loss_last=rows[-1]["loss"], first_step=rows[0], resources=task.resources()))
                        del task
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    measurements.append(dict(batch=batch,method=method,failure=str(e)))
                    save(out/"benchmark.json",measurements)
                    return measurements
                gc.collect()
                if device=="mps":
                    torch.mps.empty_cache()
                save(out/"benchmark.json",measurements)
    return measurements


@torch.no_grad()
def bandwidth(data,geom,device,out):
    random = rng(730)
    out_rows = []
    for batch in range(6):
        ids,labels = data.draw("train",32,random)
        for name,feat in geom.real(ids,device).items():
            x,y = feat.chunk(2)
            for ratio in (.08,.16):
                plan = sinkhorn_plan(x,y,geom.scales[name]*ratio,80)
                p = plan/plan.sum(1,keepdim=True)
                out_rows.append(dict(batch=batch,group=name,ratio=ratio,
                    effective=float(p.square().sum(1).reciprocal().mean()),
                    weighted_same_action=float((p.cpu()*(labels[:16,None]==labels[None,16:])).sum(1).mean()),
                    nearest_ids=ids[16:][torch.cdist(x,y).argmin(1).cpu()].tolist(),
                    marginal_l1=residuals(plan).tolist()))
    save(out/"bandwidth.json",out_rows)
