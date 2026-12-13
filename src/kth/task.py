import math
from time import perf_counter

import torch

from experiments.evaluation import stream, sync
from src.mnist.task import MnistTask, check_device
from src.objectives import drifting_loss,wflow_loss
from src.transport import residuals,sinkhorn_plan
from src.kth.evaluation import gif,rng
from src.kth.model import VideoGenerator,generate,representation


def calibrate(data,variant):
    random = rng(923)
    costs = []
    for _ in range(16):
        ids,_ = data.draw("train",32,random)
        a,b = representation(data.pixels(ids),variant).chunk(2)
        costs.append(.5*(a-b).square().sum(1))
    value = float(torch.cat(costs).median())
    if not math.isfinite(value) or value<=0:
        raise ValueError("Invalid training cost calibration")
    return value


class VideoTask(MnistTask):
    """Reuse M4's model/Adam/stream checkpoint protocol and device resource sampler."""
    def __init__(self,c,data,reader,path,parent=None):
        self.started,self.prior_seconds = perf_counter(),0.
        self.c,self.device,self.data,self.reader,self.path = c,c["device"],data,reader,path
        check_device(self.device)
        torch.manual_seed(c["rng_seeds"]["init"])
        self.model = VideoGenerator(c["size"],c["frames"])
        ids,_ = data.draw("train",192,rng(924),balanced=True)
        self.model.initialize_background(data.pixels(ids))
        self.model.to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(),lr=c["lr"])
        self.streams = {k:stream(c,k) for k in ("data","query","reference")}
        self.step = 0
        if parent is not None:
            self.restore(parent["task"])
            self.prior_seconds = 0.

    def generated(self,generator):
        z = torch.randn(self.c["batch"],64,generator=generator)
        return representation(self.model(z.to(self.device)),self.c["representation"])

    def real(self,generator):
        ids,labels = self.data.draw("train",self.c["batch"],generator)
        x = self.data.pixels(ids).to(self.device)
        return representation(x,self.c["representation"]),ids,labels

    def train(self,step):
        self.step = step
        start = perf_counter()
        r,ids,labels = self.real(self.streams["data"])
        x = self.generated(self.streams["query"])
        if self.c["method"]=="wflow":
            with torch.no_grad():
                y = self.generated(self.streams["reference"])
            loss = wflow_loss(x,r,y,**self.c["objective"])
        else:
            loss = drifting_loss(x,r,**self.c["objective"])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        sync(self.device)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite video training loss")
        elapsed = perf_counter()-start
        if self.c["phase"]!="production" and step==70 and self.active_seconds()/step*self.c["steps"]>self.c["run_seconds"]:
            raise TimeoutError("Measured pilot throughput exceeds its wall budget")
        return dict(loss=value,update_seconds=elapsed,active_wall_seconds=self.active_seconds(),
                    global_step=self.c["offset"]+step,real_counts=labels.bincount(minlength=6).tolist(),
                    real_clip_indices=ids.tolist())

    @torch.inference_mode()
    def diagnose(self):
        if self.c["method"]!="wflow":
            return {}
        x = self.generated(stream(self.c,"diagnostic_query"))
        real,_,_ = self.real(stream(self.c,"diagnostic_data"))
        obj = self.c["objective"]
        plans = {}
        for key,y in (("cross",real),("self",self.generated(stream(self.c,"diagnostic_reference")))):
            vals = residuals(sinkhorn_plan(x,y,obj["epsilon"],obj["iterations"])).tolist()
            if any(not math.isfinite(v) or v>.02 for v in vals):
                raise FloatingPointError(f"{key} marginal probe at step {self.step}: {vals}")
            plans[key] = vals
        return dict(kind="transport_probe",plans=plans)

    def evaluate(self,n):
        global_step = self.c["offset"]+self.step
        clips = generate(self.model,8,self.c["rng_seeds"]["gallery"])
        name = f"clips-{global_step:06d}.gif"
        gif(self.path/name,clips,32//self.c["frames"])
        return dict(gallery=name,global_step=global_step,**self.reader.score(self.model,self.c,"validation",n))
