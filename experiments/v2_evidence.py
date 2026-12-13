"""Collect bounded pilot evidence, replay portable weights and compare identically seeded galleries."""
import json
import shutil
import torch

from experiments.configuration import ROOT, read
from experiments.kth_v2 import ASSETS, EVIDENCE, ROOT_RUNS
from experiments.registry import save, sha
from experiments.v2_kit import audit
from src.kth.data import Clips
from src.kth.evaluation import Reader, gif, rng
from src.kth.model import generate
from src.visual_v2.models import ActionNet, load_generator as subpixel
from src.visual_v2.resize import load_generator
from src.visual_v2.task import GeneratorTask, Geometry


PILOT_PAIRS = ("pair-3d9aa7bb3917815d","pair-90809f0431ae83bc",
               "pair-30b701320326bd33","pair-1db0751915ef599c")


def checker(clips):
    x = clips[:,:,8:-8]
    return float((x[:,:,::2,::2] - x[:,:,1::2,::2] -
                  x[:,:,::2,1::2] + x[:,:,1::2,1::2]).abs().mean()/4)


def reader_report(data):
    ids, labels = data.draw("validation",480,rng(721),balanced=True)
    subjects = torch.tensor([data.meta[i]["person"] for i in ids])
    people = subjects.unique()
    boot = torch.randint(len(people),(4000,len(people)),generator=rng(192))
    nets, reports = {}, {}
    historical = Reader(data)
    predictions = {"historical":historical.votes(historical.embed_ids(ids)).argmax(1)}
    for role in ("encoder","evaluator"):
        path, = ASSETS.glob(role+"-*/record.json")
        record = read(path)
        nets[role] = ActionNet(record["recipe"]["width"]).eval().requires_grad_(False)
        nets[role].load_state_dict(torch.load(path.with_name("weights.pt"),weights_only=True,map_location="cpu"))
        with torch.no_grad():
            predictions[role] = torch.cat([nets[role](data.pixels(b)).argmax(1) for b in ids.split(16)])
        reports[role] = record
    for role,pred in predictions.items():
        ok = pred==labels
        by_person = torch.tensor([[int(ok[subjects==s].sum()),int((subjects==s).sum())] for s in people])
        sums = by_person[boot].sum(1)
        intervals = (sums[:,0]/sums[:,1]).quantile(torch.tensor([.025,.975]))
        reports.setdefault(role,{})["same_validation_cpu"] = dict(n=len(ok),accuracy=float(ok.float().mean()),
            confusion=(6*labels+pred).bincount(minlength=36).reshape(6,6).tolist(),
            subject_resampled_95=intervals.tolist(),subject_counts=by_person.tolist(),subjects=people.tolist())
    save(EVIDENCE/"readers.json",reports)
    return nets


def reports():
    torch.set_num_threads(2)
    data = Clips(64)
    nets = reader_report(data)
    root = EVIDENCE/"pilots"
    root.mkdir(exist_ok=True)
    index = {}
    for pair in PILOT_PAIRS:
        folder = ROOT_RUNS/pair
        source = folder/"validation-selection.json"
        selection = read(source)
        chosen = selection["selected"]
        c = read(ROOT_RUNS/chosen["wflow"]["run"]/"config.json")
        if c["phase"]!="pilot":
            continue
        name = c["version"].removeprefix("m5-v2-")+"-"+c["representation"]
        out = root/name
        out.mkdir(exist_ok=True)
        primary = name=="resize-groups"
        archive = folder.with_name(folder.name+"-validation.zip")
        index[name] = dict(pair=folder.name,archive=audit(archive),selection=selection["global_step"],methods={})
        shutil.copyfile(source,out/"selection.json")
        for method,choice in chosen.items():
            run = ROOT_RUNS/choice["run"]
            config = read(run/"config.json")
            manifest = read(run/"manifest.json")
            lines = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
            events = [r for r in lines if r["kind"]!="train" or "parameter_update_l2" in r]
            save(out/(method+"-diagnostics.json"),events)
            for f in ("manifest.json","config.json","initial.json"):
                shutil.copyfile(run/f,out/(method+"-"+f))
            for f in ("clips-000000.gif","clips-000150.gif"):
                if primary and (f!="clips-000000.gif" or method=="wflow"):
                    shutil.copyfile(run/f,out/(method+"-"+f))
            report = read(folder/("validation-"+method+".json"))
            for ext in ("gif","pt") if primary else ("gif",):
                shutil.copyfile(folder/(method+"."+ext),out/(method+"."+ext))
            save(out/(method+"-validation.json"),report)
            path = folder/(method+".pt")
            loader = load_generator if c["version"]=="m5-v2-resize" else subpixel
            draws = generate(loader(path),8,c["rng_seeds"]["gallery"])
            row = dict(run=choice["run"],elapsed=manifest["elapsed"],resources=manifest["resources"],
                       checker_2x2=checker(draws),batch1_latency_s=report["batch1_latency_s"])
            if primary:
                ordinary = generate(loader(path,ema=False),8,c["rng_seeds"]["gallery"])
                gif(out/(method+"-ordinary.gif"),ordinary,2)
                row["ordinary_vs_ema_mae"] = float((ordinary-draws).abs().mean())
                geom = Geometry(data,nets["encoder"],"groups",c["weights"],"cpu")
                cfg = dict(config,device="cpu")
                task = GeneratorTask(cfg,data,geom,None,out)
                task.model = loader(path)
                independent = []
                for seed in (812,813,814):
                    task.c["rng_seeds"] = {k:v+seed for k,v in config["rng_seeds"].items()}
                    independent.append(dict(seed_offset=seed,**task.diagnose()))
                save(out/(method+"-multibatch.json"),independent)
            index[name]["methods"][method]=row
        if primary:
            shutil.copytree(folder/"validation-blinded",out/"blinded",dirs_exist_ok=True)
            shutil.copyfile(folder/"validation-reference-ids.json",out/"blind-reference-ids.json")
    ids,_ = data.draw("validation",240,rng(731),balanced=True)
    index["real_checker_2x2"]=checker(data.pixels(ids))
    index["capacity_resize_head_sha256"]=sha(ROOT/"src/visual_v2/resize.py")
    save(root/"index.json",index)
    digits = EVIDENCE/"mnist"
    digits.mkdir(exist_ok=True)
    for cfg in (ROOT/"results/runs/mnist-v2").glob("*/config.json"):
        c = read(cfg)
        if c["phase"]=="pilot" and (cfg.parent/"report.json").is_file():
            for f in ("report.json","gallery.png","config.json","manifest.json","mnist-v2.pt"):
                shutil.copyfile(cfg.parent/f,digits/(c["method"]+"-"+f))
    print("Audited",sum(isinstance(s,dict) and "archive" in s for s in index.values()),"paired exports")


if __name__=="__main__":
    reports()
