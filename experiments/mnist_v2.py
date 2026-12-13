"""Secondary balanced-digit study. Use separate V2 weights and the frozen M4 evaluation reader."""
import argparse
import copy
import signal
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from experiments.configuration import ROOT, STREAMS, Job, digest, read
from experiments.evaluation import stream
from experiments.kth import register, source_snapshot
from experiments.registry import atomic, lock, save, sha
from experiments.runner import execute
from src.mnist.data import CACHE, load_parts, prepare
from src.mnist.evaluation import evaluate
from src.mnist.inference import generate
from src.mnist.models import DigitReader
from src.mnist.task import MnistTask, check_device
from src.objectives import wflow_loss, drifting_loss
from src.transport import sinkhorn_plan, residuals


class Up(nn.Module):
    def __init__(self, a,b):
        super().__init__()
        self.skip = nn.Conv2d(a,b,1)
        self.block = nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                                   nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b))

    def forward(self,x):
        x = F.interpolate(x,scale_factor=2,mode="nearest")
        return F.silu((self.skip(x)+self.block(x))/2**.5)


class DigitGenerator(nn.Module):
    latent_dim = 128
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(128,64*7*7),nn.Unflatten(1,(64,7,7)),
                                    Up(64,48),Up(48,24),nn.Conv2d(24,1,3,padding=1),nn.Sigmoid())

    def forward(self,x):
        return self.layers(x)


def features(net,x):
    fine = net.features[:2](x)
    middle = net.features[2:4](fine)
    embedding = net.features[4:](middle)
    terms = [x.flatten(1),F.avg_pool2d(fine,2).flatten(1),embedding]
    return [v/v.shape[1]**.5 for v in terms]


def load_generator(path,device="cpu",ema=True):
    cp = torch.load(path,map_location="cpu",weights_only=True)
    if cp["format"]!="mnist-v2":
        raise ValueError("Expected MNIST V2 inference weights")
    m = DigitGenerator()
    m.load_state_dict(cp["ema" if ema else "ordinary"])
    return m.to(device).eval()


class DigitTask(MnistTask):
    def __init__(self,c,parts,encoder,reader):
        self.c,self.device,self.parts,self.encoder,self.reader = c,c["device"],parts,encoder,reader
        self.started,self.prior_seconds = perf_counter(),0.
        self.prior = torch.tensor(c["prior"])
        torch.manual_seed(c["rng_seeds"]["init"])
        self.model = DigitGenerator().to(self.device)
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.opt = torch.optim.Adam(self.model.parameters(),lr=c["lr"])
        self.streams = {k:stream(c,k) for k in ("data","query","reference")}

    def generated(self,g):
        return features(self.encoder,self.model(torch.randn(self.c["batch"],128,generator=g).to(self.device)))

    def train(self,step):
        c = self.c
        data,labels = self.parts["train"].draw(c["batch"],self.prior,self.streams["data"])
        x = self.generated(self.streams["query"])
        with torch.no_grad():
            r = features(self.encoder,data.to(self.device))
            y = self.generated(self.streams["reference"]) if c["method"]=="wflow" else None
        terms = []
        for i,(scale,weight) in enumerate(zip(c["scales"],c["weights"])):
            loss = (wflow_loss(x[i],r[i],y[i],.16*scale,80)/scale if y is not None
                    else drifting_loss(x[i],r[i]))
            terms.append(weight*loss)
        loss = sum(terms)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite MNIST V2 loss")
        self.opt.param_groups[0]["lr"] = c["lr"]*min(step/50,1.)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()),list(self.model.parameters()),max(1/step,.005))
        return dict(loss=loss.item(),real_counts=labels.bincount(minlength=10).tolist())

    def evaluate(self,n):
        return evaluate(self.ema,self.reader,self.parts["validation"],self.c,n,"validation")

    @torch.no_grad()
    def diagnose(self):
        if self.c["method"]=="drifting":
            return {}
        x = self.generated(stream(self.c,"diagnostic_query"))
        y = self.generated(stream(self.c,"diagnostic_reference"))
        r,_ = self.parts["train"].draw(self.c["batch"],self.prior,stream(self.c,"diagnostic_data"))
        errors = [residuals(sinkhorn_plan(a,d,s*.16,80)).max().item()
                  for a,b,c,s in zip(x,y,features(self.encoder,r.to(self.device)),self.c["scales"]) for d in (b,c)]
        if max(errors)>.02:
            raise FloatingPointError("MNIST marginal L1 above .02")
        return dict(kind="transport_probe",marginal_l1=errors)

    def state(self):
        return dict(**super().state(),ema=self.ema.state_dict())

    def restore(self,state):
        super().restore(state)
        self.ema.load_state_dict(state["ema"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("pilot","production"))
    p.add_argument("--device",default="mps",choices=("cpu","mps"))
    args = p.parse_args()
    check_device(args.device)
    torch.set_num_threads(2)
    assets = prepare()
    settings = read(ROOT/"configs/mnist-v2.json")
    root = ROOT/"results/runs/mnist-v2"
    parts = load_parts(CACHE,("train","validation"))
    reader = DigitReader().eval().requires_grad_(False)
    reader.load_state_dict(torch.load(CACHE/"reader.pt",map_location="cpu",weights_only=True))
    source = dict(source_snapshot(), **{"experiments/mnist_v2.py":sha(Path(__file__))})
    prior = torch.full((10,),.1)
    stop = []
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:stop.append(("interrupted","operator interrupt")))
    with lock(root):
        torch.manual_seed(625)
        net = DigitReader().to(args.device)
        feature_file = root/("encoder-"+digest([assets["files"],source,args.device,settings["encoder_steps"]])[:16]+".pt")
        if not feature_file.exists():
            opt = torch.optim.Adam(net.parameters(),lr=.001)
            g = torch.Generator().manual_seed(626)
            for i in range(settings["encoder_steps"]):
                x,labels = parts["train"].draw(96,prior,g)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(x.to(args.device)),labels.to(args.device)).backward()
                opt.step()
                if stop:
                    raise InterruptedError("Stopped during bounded encoder preparation")
            atomic(feature_file,lambda f:torch.save(net.cpu().state_dict(),f))
        net.load_state_dict(torch.load(feature_file,map_location="cpu",weights_only=True))
        net.to(args.device).eval().requires_grad_(False)
        images,_ = parts["train"].draw(256,prior,torch.Generator().manual_seed(627))
        scales = []
        for v in features(net,images.to(args.device)):
            a,b = v.chunk(2)
            scales.append(float(.5*(a-b).square().sum(1).median()))
        steps = settings[args.phase+"_steps"]
        for method in ("wflow","drifting"):
            c = dict(dataset="mnist-v2",method=method, device=args.device,precision="float32",threads=2,
                     phase=args.phase,seed_id=628, rng_seeds={k:int(digest([628,k])[:15],16) for k in STREAMS},
                     prepared_sha256=digest(assets),parent=None,source_revision=digest(source),encoder=sha(feature_file),
                     batch=settings["batch"],lr=settings["lr"],scales=scales,weights=settings["weights"],prior=[.1]*10,
                     steps=steps,run_seconds=6*3600 if args.phase=="production" else 180,
                     retained_steps=[steps//2,steps],evaluate_every=min(1000,steps//2),diagnose_every=min(250,steps//2),
                     checkpoint_every=min(250,steps//2),periodic_samples=500,final_samples=500)
            j = Job(c,args.phase,0,digest(c))
            m = register(root,j,source)
            status = execute(root,j,m,lambda _:stop[0] if stop else None,1,lambda c:DigitTask(c,parts,net,reader))
            if status!="completed":
                raise RuntimeError(m.get("reason",status))
            folder = root/j.id
            cp = torch.load(folder/m["artifacts"]["final_checkpoint"],map_location="cpu",weights_only=True)
            portable = folder/"mnist-v2.pt"
            atomic(portable,lambda f:torch.save(dict(format="mnist-v2",config=c,ordinary=cp["task"]["model"],
                                                     ema=cp["task"]["ema"]),f))
            trained = load_generator(portable)
            grid = generate(trained,64,441).reshape(8,8,28,28).permute(0,2,1,3).reshape(224,224)
            Image.fromarray((grid*255).round().byte().numpy()).save(folder/"gallery.png")
            split = "test" if args.phase=="production" else "validation"
            part = parts[split] if split in parts else load_parts(CACHE,(split,))[split]
            save(folder/"report.json",evaluate(trained,reader,part,c,10000 if split=="test" else 1000,split))
            print(method,folder,flush=True)


if __name__=="__main__":
    main()
