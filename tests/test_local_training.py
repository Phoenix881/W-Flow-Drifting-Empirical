"""Cheap checks by default. WFLOW_LOCAL_SMOKE=mps enables a temporary real-state integration."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
from time import monotonic
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image
from experiments.configuration import ROOT, Job, digest, read
from experiments.local_inputs import Assets, METHODS, Parents, load
from experiments.local_review import review, shared_budget, transfer
from experiments import local_training as cli
from experiments.registry import lock, sha


class LocalQueue(unittest.TestCase):
    def test_time_limit_and_balancing(self):
        class ParentsStub:
            base = 100
        class AssetsStub:
            parents = ParentsStub()
        states = {m:dict(completed_steps=0,elapsed=dict(wall_seconds=0)) for m in METHODS}
        jobs = {m:Job({"method":m},"test",0,m) for m in METHODS}
        order = []
        tick = [0.]
        def execute(_,job,m,reason,*args):
            while not reason(m["completed_steps"]):
                order.append(job.id)
                m["completed_steps"]+=1
                tick[0]+=1.
            return "interrupted"
        with patch.object(cli,"monotonic",side_effect=lambda:tick[0]), patch.object(cli,"execute",side_effect=execute):
            for n in range(1,9):
                cli.train(Path("."),jobs,states,AssetsStub(),104,n,[],quantum=2)
        self.assertEqual(len(order),8)
        self.assertEqual(order[:2],["wflow","drifting"])
        self.assertEqual([m["completed_steps"] for m in states.values()],[4,4])

    def test_lock_and_mismatched_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with lock(root), self.assertRaisesRegex(RuntimeError,"Another writer"), lock(root):
                pass
            jobs = {k:Job(dict(device="cpu",precision="float32",threads=2),"test",0,k) for k in METHODS}
            (root/"lineage.json").write_text('{"runs":{},"environment":{}}')
            with self.assertRaisesRegex(ValueError,"source"):
                cli.open_lineage(root,jobs,{},False)

    @unittest.skipUnless(os.environ.get("WFLOW_LOCAL_SMOKE") in ("mps","cpu"),"Opt-in real parent smoke")
    def test_real_migrations_review_export_resume(self):
        from app.catalog import local_pairs
        from app.inference import Inference
        from app.local_import import publish_archive
        from src.mnist.task import check_device
        device = os.environ["WFLOW_LOCAL_SMOKE"]
        check_device(device)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("image","video"):
                parents = Parents(kind)
                assets = Assets(parents,device)
                source, prodjobs = cli.resolve(parents,device)
                path = root/"runs"/kind/device
                jobs = {}
                for method,j in prodjobs.items():
                    # Only test controls differ. The source states and training math are unchanged.
                    c = dict(j.config,steps=8,target=parents.base+8,retained_steps=[8],
                             phase="smoke",diagnose_every=8,evaluate_every=8,checkpoint_every=4)
                    jobs[method] = Job(c,"smoke",0,digest(c))
                ms = cli.open_lineage(path,jobs,source,True)
                cli.train(path,jobs,ms,assets,parents.base+4,monotonic()+120,[],quantum=4)
                for method,m in ms.items():
                    state = load(path/jobs[method].id/"latest.pt")
                    self.assertEqual(m["status"],"interrupted")
                    self.assertEqual(state["step"],4)
                    self.assertTrue(all(float(v["step"])==parents.base+4 for v in state["task"]["optimizer"]["state"].values()))
                ms = cli.open_lineage(path,jobs,source,True)
                cli.train(path,jobs,ms,assets,parents.base+8,monotonic()+120,[],quantum=4)
                self.assertEqual(shared_budget(parents,ms),parents.base+8)
                draws = []
                for method,m in ms.items():
                    self.assertEqual(m["status"],"completed")
                    run = path/jobs[method].id
                    rows = [json.loads(x) for x in (run/"metrics.jsonl").read_text().splitlines()]
                    trained = [r for r in rows if r["kind"]=="train"]
                    self.assertEqual([r["global_step"] for r in trained],list(range(parents.base+1,parents.base+9)))
                    draws.append([r.get("real_clip_indices",r["real_counts"]) for r in trained])
                    self.assertEqual([r["split"] for r in rows if r["kind"]=="evaluation"],["validation"])
                    state = load(run/"step-8.pt")
                    self.assertTrue(all(float(v["step"])==parents.base+8 for v in state["task"]["optimizer"]["state"].values()))
                    task = assets.task(jobs[method].config,run)
                    for i in range(1,9):
                        task.train(i)
                    for stream in task.streams:
                        self.assertTrue(torch.equal(task.streams[stream].get_state(),state["task"]["streams"][stream]))
                    for value in parents.states[method]["task"]["optimizer"]["state"].values():
                        self.assertEqual(float(value["step"]),parents.base)
                    # GPU kernels may differ across launches; compare state progression separately.
                    if device=="cpu":
                        torch.testing.assert_close(task.model.state_dict(),state["task"]["model"],rtol=0,atol=0)
                        torch.testing.assert_close(task.ema.state_dict(),state["task"]["ema"],rtol=0,atol=0)
                        torch.testing.assert_close(task.opt.state_dict(),state["task"]["optimizer"],rtol=0,atol=0)
                    print("SMOKE",kind,method,m["attempt"],"attempts, seconds/update",round(m["elapsed"]["training_seconds"]/8,4))
                self.assertEqual(draws[0],draws[1])
                budget = parents.base+8
                folder = review(path,parents,ms,budget,"validation",device)
                dest = root/"artifacts/exports"
                archive = transfer(folder,path,parents,ms,budget,dest=dest)
                with patch("app.local_import.ROOT",root):
                    publish_archive(archive,sha(archive))
                self.assertFalse((path.parent/"official.json").exists())
                for model in local_pairs(root):
                    actual,_ = Inference({model.id:model}).generate(model,17,2,"ema")
                    self.assertEqual(tuple(actual.shape),(2,*model.output_shape))
                with ZipFile(archive) as z:
                    for method in METHODS:
                        state = load(io.BytesIO(z.read(f"states/{method}-{budget}.pt")))
                        self.assertEqual(state["step"],8)
                    export_root = root/("extracted-"+kind)
                    for name in z.namelist():
                        if name.startswith("code/") or name in ("wflow.pt","drifting.pt"):
                            z.extract(name,export_root)
                loader = "experiments.mnist_v2" if kind=="image" else "src.visual_v2.resize"
                shape = (1,1,28,28) if kind=="image" else (1,16,64,64)
                script = (f"from {loader} import load_generator\nimport torch\n"
                          f"for method in ('wflow','drifting'):\n"
                          f"    assert tuple(load_generator('../'+method+'.pt')(torch.zeros(1,128)).shape)=={shape}")
                subprocess.run([sys.executable,"-c",script],cwd=export_root/"code",
                               env=dict(os.environ,PYTHONPATH=""),check=True,timeout=30)

                if kind=="image":
                    def fixture_eval(model, reader, part, config, n, split):
                        self.assertTrue((path.parent/"official.json").exists())
                        self.assertEqual((split,n),("test",10000))
                        return dict(split=split,n=n)
                    # Exercise the official seal without reading official test images.
                    with patch("experiments.local_review.load_parts",return_value={"test":assets.parts["validation"]}), \
                         patch("experiments.local_review.evaluate",side_effect=fixture_eval) as scored:
                        review(path,parents,ms,budget,"test",device)
                        review(path,parents,ms,budget,"test",device)
                        self.assertEqual(scored.call_count,2)
                        with self.assertRaisesRegex(ValueError,"different official endpoint"):
                            review(path,parents,ms,parents.base,"test",device)

    @unittest.skipUnless(os.environ.get("WFLOW_LOCAL_SMOKE") in ("mps","cpu"),"Opt-in short session clocks")
    def test_cli_timed_pause_and_resume(self):
        device = os.environ["WFLOW_LOCAL_SMOKE"]
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli,"RUNS",Path(tmp)):
            args = ["image","--budget","30000","--device",device,"--hours","0.001"]
            handlers = {s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
            try:
                path = Path(tmp)/"image"/device
                for i in range(2):
                    begin = monotonic()
                    cli.main(args)
                    self.assertLess(monotonic()-begin,15)
                    runs = read(path/"lineage.json")["runs"]
                    counts = [read(path/runs[m]/"manifest.json")["completed_steps"] for m in METHODS]
                    if i==0:
                        self.assertGreater(counts[0],0)
                    else:
                        self.assertGreater(min(counts),0)
                    self.assertLess(max(counts),250)
                self.assertFalse((path.parent/"official.json").exists())
            finally:
                for sig,handler in handlers.items():
                    signal.signal(sig,handler)

    def test_production_website_routes(self):
        try:
            from app.main import create_app
        except ModuleNotFoundError:
            self.skipTest("Install the demo environment for website integration")
        from fastapi.testclient import TestClient
        with TestClient(create_app()) as client:
            entries = client.get("/lab-api/catalog").json()["models"]
            for variant,count in (("m4",4),("mnist-v2",4),(next(e["variant"] for e in entries if e["lab"]=="video" and e["preferred"]),2)):
                ids = [e["id"] for e in entries if e["variant"]==variant]
                if len(ids)!=2:
                    self.skipTest("Install the documented production artifacts")
                r = client.post("/lab-api/generate",json=dict(ids=ids,seed=71,count=count,device="cpu",
                              weights="ordinary" if variant=="m4" else "ema"))
                self.assertEqual(r.status_code,200,r.text[:160])
                self.assertEqual(len(r.json()["series"]),2)
                for series in r.json()["series"]:
                    key = "gif" if variant.startswith("local-") else "image"
                    media = Image.open(io.BytesIO(base64.b64decode(series[key].split(",",1)[1])))
                    if variant.startswith("local-"):
                        self.assertEqual((media.size,media.n_frames,series["fps"]),((128,64),16,12.5))
                        self.assertEqual(base64.b64decode(series["video"].split(",",1)[1])[4:8],b"ftyp")
                    else:
                        self.assertEqual((media.format,media.size),("PNG",(56,56)))
