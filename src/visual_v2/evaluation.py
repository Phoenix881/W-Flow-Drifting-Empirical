"""Independent supervised and historical KTH evaluation, on fixed balanced references."""
import csv
import math
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.evaluation import sync
from experiments.registry import save
from src.kth.evaluation import Reader, gif, rng
from src.kth.model import generate


def wilson(correct, n):
    z = 1.96
    p = correct/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    width = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-width, center+width]


class Evaluation:
    def __init__(self, data, evaluator, device):
        self.data, self.net, self.device = data, evaluator, device
        self.old = Reader(data)
        ids = torch.cat(data.groups["train"])
        emb = torch.cat([self.embedding(data.pixels(chunk))[0] for chunk in ids.split(24)])
        self.mean, self.std = emb.mean(0), emb.std(0).clamp_min(.05)
        self.projections = F.normalize(torch.randn(64, emb.shape[1], generator=rng(819)),dim=1)
        self.references = {}

    @torch.no_grad()
    def embedding(self, clips):
        emb = self.net.maps(clips.to(self.device))[-1]
        return emb.cpu(), self.net.head(emb).softmax(1).cpu()

    @torch.no_grad()
    def __call__(self, model,c,split,n):
        old = self.old.score(model,c,split,n)
        seed = c["rng_seeds"]["evaluation_data"]
        key = (split,n,seed)
        if key not in self.references:
            ids,labels = self.data.draw(split,n,rng(seed),balanced=True)
            ref = torch.cat([self.embedding(self.data.pixels(b))[0] for b in ids.split(16)])
            self.references[key] = (ref-self.mean)/self.std, labels
        ref,labels = self.references[key]
        fake = generate(model,n,c["rng_seeds"]["evaluation_latent"])
        out = [self.embedding(b) for b in fake.split(16)]
        emb = (torch.cat([x for x,_ in out])-self.mean)/self.std
        conf, pred = torch.cat([p for _,p in out]).max(1)
        sw = float(((emb@self.projections.T).sort(0).values-(ref@self.projections.T).sort(0).values).abs().mean())
        counts = pred.bincount(minlength=6)
        def traces(x, groups):
            return [float(x[groups==a].var(0).sum()) if (groups==a).sum()>1 else None for a in range(6)]
        div = float(emb.var(0).sum()/ref.var(0).sum().clamp_min(1e-6))
        tv = float(.5*(counts/n-1/6).abs().sum())
        # Predefined validation-only selection across matched global updates (average both methods).
        score = sw + .25*tv + .1*abs(math.log(max(div,1e-6)))
        for metric in ("static_fraction","flicker_fraction"):
            score += .25*abs(old["generated"][metric]-old["real"][metric])
        learned = dict(sliced_w1=sw,counts=counts.tolist(), vote_intervals=[wilson(int(x),n) for x in counts],
                       accepted_counts=pred[conf>=.7].bincount(minlength=6).tolist(),
                       ambiguous_fraction=float((conf<.7).float().mean()), tv=tv, diversity_ratio=div,
                       generated_trace_by_action=traces(emb,pred), real_trace_by_action=traces(ref,labels))
        return dict(**old, learned=learned, selection_score=score)


@torch.inference_mode()
def latency(model,device):
    times = []
    z = torch.zeros(1,model.latent,device=device)
    for i in range(13):
        sync(device)
        start = perf_counter()
        model(z)
        sync(device)
        if i>=3:
            times.append(perf_counter()-start)
    return statistics.median(times)


def blind_sheet(folder, real, models, seed):
    folder.mkdir(exist_ok=True,parents=True)
    clips = [("real",i,x) for i,x in enumerate(real)]
    for method, model in models.items():
        clips.extend((method,i,x) for i,x in enumerate(generate(model,len(real),seed)))
    order = torch.randperm(len(clips),generator=rng(1921)).tolist()
    key = {}
    with (folder/"ratings.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip","person_visible_0_1_2","action_or_ambiguous","continuity_0_1_2","notes"])
        for n,j in enumerate(order):
            role,i,x = clips[j]
            name = f"clip-{n+1:02d}.gif"
            gif(folder/name,x[None],2)
            writer.writerow([name,"","","",""])
            key[name] = dict(source=role,index=i)
    save(folder/"key-withhold-from-raters.json",key)
