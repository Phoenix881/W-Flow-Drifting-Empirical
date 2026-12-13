"""CPU temporal controls and a train-only nearest-neighbor action reader."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from experiments.registry import atomic
from src.kth.model import generate


def rng(seed):
    return torch.Generator().manual_seed(seed)


def descriptor(x):
    # Independent fixed features: localized motion energy over four time bins,
    # horizontal/vertical edge density, and changes in the motion envelope.
    crop = x[:,:,x.shape[-2]//8:-x.shape[-2]//8]
    delta = crop[:,1:]-crop[:,:-1]
    fields = [z.abs().mean(1,keepdim=True) for z in delta.tensor_split(4,dim=1)]
    fields += [(crop[:,:,:,1:]-crop[:,:,:,:-1]).abs().mean(1,keepdim=True),
               (crop[:,:,1:]-crop[:,:,:-1]).abs().mean(1,keepdim=True),
               delta.mean(1,keepdim=True).abs()]
    return torch.cat([F.adaptive_avg_pool2d(z,(4,6)).flatten(1) for z in fields],dim=1)


def temporal(x):
    x = x[:,:,x.shape[-2]//8:-x.shape[-2]//8]
    d = x[:,1:]-x[:,:-1]
    return torch.stack([x.mean((1,2,3)),x.std((1,2,3)),d.abs().mean((1,2,3)),
                        (d[:,1:]-d[:,:-1]).abs().mean((1,2,3))],1)


def gif(path,clips,stride):
    """Fixed row-major grid with playback at the acquisition sampling interval."""
    if not torch.isfinite(clips).all():
        raise ValueError("Nonfinite video")
    x = (clips.clamp(0,1)*255).round().byte().numpy()
    n,t,h,w = x.shape
    cols = min(4,n)
    rows = (n+cols-1)//cols
    x = np.pad(x,((0,rows*cols-n),(0,0),(0,0),(0,0)))
    grid = x.reshape(rows,cols,t,h,w).transpose(2,0,3,1,4).reshape(t,rows*h,cols*w)
    frames = [Image.fromarray(a).resize((cols*128,rows*128),Image.Resampling.NEAREST) for a in grid]
    atomic(Path(path),lambda f:frames[0].save(f,"GIF",save_all=True,append_images=frames[1:],
                                              loop=0,duration=40*stride,disposal=2))


class Reader:
    def __init__(self,data):
        self.data = data
        ids = torch.cat(data.groups["train"])
        features,stats = [],[]
        for chunk in ids.split(32):
            x = data.pixels(chunk)
            features.append(descriptor(x))
            stats.append(temporal(x))
        raw = torch.cat(features)
        self.mean,self.std = raw.mean(0),raw.std(0).clamp_min(.001)
        self.bank = (raw-self.mean)/self.std
        self.labels = torch.tensor([data.meta[i]["action"] for i in ids])
        values = torch.cat(stats)
        self.floor = float(values[:,2].quantile(.05))
        self.ceiling = float(values[:,3].quantile(.95))
        # Reliability decision made on a reproducible balanced validation sample.
        valid,targets = data.draw("validation",240,rng(711),balanced=True)
        probs = self.votes(self.embed_ids(valid))
        pred = probs.argmax(1)
        matrix = (6*targets+pred).bincount(minlength=36).reshape(6,6)
        recalls = matrix.diag()/matrix.sum(1)
        self.validation = dict(n=len(valid),accuracy=float((pred==targets).float().mean()),
                               recalls=recalls.tolist(),confusion=matrix.tolist(),
                               usable=bool(recalls.mean()>=.65 and recalls.min()>=.35))

    def embed(self,x):
        return (descriptor(x)-self.mean)/self.std

    def embed_ids(self,ids):
        return torch.cat([self.embed(self.data.pixels(chunk)) for chunk in ids.split(32)])

    def votes(self,features):
        labels = self.labels[torch.cdist(features,self.bank).topk(7,largest=False).indices]
        return F.one_hot(labels,6).float().mean(1)

    def summary(self,x):
        values = temporal(x)
        return dict(mean=values.mean(0).tolist(),quantiles=torch.quantile(values,torch.tensor([.1,.5,.9]),dim=0).tolist(),
                    static_fraction=float((values[:,2]<=self.floor).float().mean()),
                    flicker_fraction=float((values[:,3]>=self.ceiling).float().mean()))

    def score(self,model,c,split,n):
        if n%6:
            raise ValueError("Evaluation needs equal counts across six actions")
        ids,labels = self.data.draw(split,n,rng(c["rng_seeds"]["evaluation_data"]),balanced=True)
        real = self.data.pixels(ids)
        fake = generate(model,n,c["rng_seeds"]["evaluation_latent"])
        shuffle = torch.randperm(c["frames"],generator=rng(425))
        z,r = self.embed(fake),self.embed(real)
        directions = F.normalize(torch.randn(64,z.shape[1],generator=rng(426)),dim=1)
        projected = ((z@directions.T).sort(0).values-(r@directions.T).sort(0).values).abs().mean()
        votes = self.votes(z)
        pred = votes.argmax(1)
        result = dict(split=split,n=n,unique_reference=len(ids.unique()),real_counts=labels.bincount().tolist(),
                      descriptor_sliced_w1=float(projected),feature_trace_generated=float(z.var(0).sum()),
                      feature_trace_real=float(r.var(0).sum()),generated=self.summary(fake),real=self.summary(real),
                      repeated=self.summary(real[:,:1].expand_as(real)),shuffled=self.summary(real[:,shuffle]),
                      train_motion_floor=self.floor,train_acceleration_ceiling=self.ceiling,reader=self.validation)
        real_pred = self.votes(r).argmax(1)
        result["reference_reader_confusion"] = (6*labels+real_pred).bincount(minlength=36).reshape(6,6).tolist()
        result["control_checks"] = dict(repeated_is_static=result["repeated"]["mean"][2]==0,
                                        shuffle_increases_acceleration=result["shuffled"]["mean"][3]>result["real"]["mean"][3])
        if self.validation["usable"]:
            result.update(predicted_counts=pred.bincount(minlength=6).tolist(),mean_vote=float(votes.max(1).values.mean()),
                          accepted_counts=pred[votes.max(1).values>=.6].bincount(minlength=6).tolist(),
                          ambiguous_fraction=float((votes.max(1).values<.6).float().mean()),
                          within_action_trace=[float(z[pred==a].var(0).sum()) if (pred==a).sum()>1 else None
                                               for a in range(6)],
                          real_within_action_trace=[float(r[labels==a].var(0).sum()) for a in range(6)])
        return result


def neighbors(data,clips):
    ids = torch.cat(data.groups["train"])
    best = {}
    for mode in ("pixels","differences"):
        def flatten(x):
            return (x if mode=="pixels" else x[:,1:]-x[:,:-1]).flatten(1)
        query = flatten(clips)
        distances = []
        for group in ids.split(32):
            bank = flatten(data.pixels(group))
            distances.append(torch.cdist(query,bank)/bank.shape[1]**.5)
        error,pos = torch.cat(distances,1).min(1)
        best[mode] = [dict(rms=float(e),**data.meta[int(ids[i])]) for e,i in zip(error,pos)]
    return best
