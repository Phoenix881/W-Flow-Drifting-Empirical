"""Conditional fallback diagnostic: evaluate a compact video codec on untouched validation clips."""
import argparse
import statistics
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from experiments.configuration import ROOT, read
from experiments.evaluation import sync
from experiments.registry import lock, save, sha
from src.kth.data import CACHE, Clips, prepare
from src.kth.evaluation import gif, rng, temporal
from src.mnist.task import check_device
from src.visual_v2.preparation import prepare_networks, store


class Codec(nn.Module):
    """Encode four consecutive frames per temporal group with no encoder-to-decoder skips."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(4,24,5,2,2),nn.SiLU(),
                                     nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
                                     nn.Conv2d(32,8,3,2,1))
        layers = []
        for a,b in ((8,32),(32,24),(24,16)):
            layers.extend([nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),
                           nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU()])
        self.decoder = nn.Sequential(*layers,nn.Conv2d(16,4,3,padding=1),nn.Sigmoid())

    def encode(self,x):
        return self.encoder(x[:,:,8:-8].reshape(-1,4,48,64)).reshape(len(x),4,8,6,8)

    def decode(self,latent):
        out = self.decoder(latent.flatten(0,1)).reshape(len(latent),16,48,64)
        return F.pad(out,(0,0,8,8))

    def forward(self,x):
        return self.decode(self.encode(x))


def main(device):
    check_device(device)
    prepare()
    data = Clips(64)
    root = ROOT/"results/m5-v2/codec"
    torch.set_num_threads(2)
    torch.manual_seed(843)
    with lock(root):
        model = Codec().to(device)
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        data_hash = sha(CACHE/"prepared.json")
        code_hash = sha(Path(__file__))
        path = root/"state.pt"
        step, elapsed = 0, 0.
        if path.exists():
            cp = torch.load(path,map_location="cpu",weights_only=True)
            if (cp["data"],cp["source"],cp["device"])!=(data_hash,code_hash,device):
                raise ValueError("Incompatible diagnostic codec")
            model.load_state_dict(cp["model"])
            opt.load_state_dict(cp["optimizer"])
            step,elapsed = cp["step"],cp["seconds"]
        start = perf_counter()
        for i in range(step+1,801):
            ids,_ = data.draw("train",12,rng(843000+i))
            x = data.pixels(ids).to(device)
            y = model(x)
            error = y[:,:,8:-8]-x[:,:,8:-8]
            active = x[:,:,8:-8]
            weight = 1+8*(active-active.median(-1,keepdim=True).values).abs()
            loss = (error.abs()*weight).mean()+.5*error.diff(dim=1).abs().mean()+.5*error.diff(dim=3).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i%100==0:
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite reconstruction loss")
                store(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),source=code_hash,data=data_hash,
                                device=device,step=i,seconds=elapsed+perf_counter()-start))
        with torch.no_grad():
            ids,labels = data.draw("validation",96,rng(844),balanced=True)
            x = data.pixels(ids)
            y = torch.cat([model(batch.to(device)).cpu() for batch in x.split(8)])
            error = x[:,:,8:-8]-y[:,:,8:-8]
            gif(root/"real.gif",x[:6],2)
            gif(root/"reconstructions.gif",y[:6],2)
            nets,_ = prepare_networks(data,ROOT/"results/runs/v2-assets",read(ROOT/"configs/kth-v2.json"),device,data_hash)
            def predictions(clips):
                return torch.cat([nets["evaluator"](b.to(device)).argmax(1).cpu() for b in clips.split(8)])
            real_pred, recon_pred = predictions(x), predictions(y)
            decoder_ms = {}
            for batch in (1,8):
                latent = model.encode(x[:batch].to(device))
                durations = []
                for i in range(15):
                    sync(device)
                    begin = perf_counter()
                    model.decode(latent)
                    sync(device)
                    if i>=5:
                        durations.append(1000*(perf_counter()-begin))
                decoder_ms[str(batch)] = statistics.median(durations)
            stats = dict(steps=800,batch=12,loss="foreground-weighted L1 + half temporal and horizontal edge L1",
                         seconds=elapsed+perf_counter()-start,device=device,parameters=sum(p.numel() for p in model.parameters()),
                         bottleneck=[4,8,6,8],train_only=True,validation_ids=ids.tolist(),mae=float(error.abs().mean()),
                         frame_delta_mae=float(error.diff(dim=1).abs().mean()),
                         motion_real=float(temporal(x)[:,2].mean()),motion_reconstructed=float(temporal(y)[:,2].mean()),
                         evaluator_real_accuracy=float((real_pred==labels).float().mean()),
                         evaluator_reconstruction_accuracy=float((recon_pred==labels).float().mean()),
                         evaluator_agreement=float((recon_pred==real_pred).float().mean()),
                         decoder_only_ms_by_batch=decoder_ms,data=data_hash,source=code_hash)
            save(root/"validation.json",stats)
            store(root/"codec.pt",dict(format="kth-v2-codec-diagnostic",weights=model.cpu().state_dict(),
                                       source=code_hash,data=data_hash))
            print("Validation MAE",stats["mae"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps"),default="mps")
    main(p.parse_args().device)
