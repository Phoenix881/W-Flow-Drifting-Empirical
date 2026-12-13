import tempfile
import unittest
from pathlib import Path

import torch
from experiments.configuration import ROOT, STREAMS, digest, read
from experiments.kth_v2 import select
from src.kth.model import generate
from src.objectives import drifting_loss, wflow_loss
from src.visual_v2.models import ActionNet
from src.visual_v2.resize import VideoGenerator, load_generator
from src.visual_v2.preparation import store
from src.visual_v2.task import Geometry


class VisualV2(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(234)

    def test_generator_portable_temporal(self):
        model = VideoGenerator().eval()
        self.assertTrue(1e6 <= sum(p.numel() for p in model.parameters()) <= 3e6)
        x = generate(model,3,42)
        self.assertEqual(tuple(x.shape),(3,16,64,64))
        self.assertTrue(x.isfinite().all() and x.min()>=0 and x.max()<=1)
        self.assertGreater(float(x.diff(dim=1).abs().sum()),0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"v2.pt"
            store(p,dict(format="m5-v2-resize",ordinary=model.state_dict(),ema=model.state_dict()))
            torch.testing.assert_close(generate(load_generator(p),3,42),x)

    def test_separate_couplings_and_query_gradient(self):
        net = ActionNet().eval().requires_grad_(False)
        clip = torch.rand(4,16,64,64,requires_grad=True)
        g = object.__new__(Geometry)
        g.variant, g.encoder = "groups",net
        x = g.raw(clip)
        g.weights = read(ROOT/"configs/kth-v2.json")["weights"]
        g.scales = {k:float(t.detach().var().clamp_min(.002)) for k,t in x.items()}
        real = {k:torch.randn_like(v,requires_grad=True) for k,v in x.items()}
        ref = {k:torch.randn_like(v,requires_grad=True) for k,v in x.items()}
        for method in ("wflow","drifting"):
            terms = g.terms(method,x,real,ref,.16,40)
            for k,v in terms.items():
                expected = (wflow_loss(x[k],real[k],ref[k],g.scales[k]*.16,40)/g.scales[k]
                            if method=="wflow" else drifting_loss(x[k],real[k]))
                torch.testing.assert_close(v,expected*g.weights[k])
            grad = torch.autograd.grad(sum(terms.values()),(clip,*real.values(),*ref.values()),
                                       allow_unused=True,retain_graph=True)
            self.assertTrue(grad[0].isfinite().all() and grad[0].norm()>0)
            self.assertTrue(all(v is None for v in grad[1:]))

    @unittest.skipUnless(torch.backends.mps.is_available(),"native MPS required")
    def test_mps_parity(self):
        x = torch.randn(2,128)
        model = VideoGenerator()
        cpu = model(x).detach()
        gpu = model.to("mps")(x.to("mps"))
        torch.testing.assert_close(gpu.cpu(),cpu,atol=6e-5,rtol=8e-4)
        gpu.square().mean().backward()
        self.assertTrue(model.seed.weight.grad.isfinite().all())

    def test_download_retries_resume_partial_file(self):
        from hashlib import sha256
        from types import SimpleNamespace
        from unittest.mock import patch
        from experiments.v2_acquire import fetch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"walking.zip"
            path.write_bytes(b"bad completed download")
            payload = b"verified source"
            calls = []
            def transfer(args):
                calls.append(args)
                part = Path(args[args.index("--output")+1])
                if len(calls)==1:
                    part.write_bytes(payload[:4])
                    return SimpleNamespace(returncode=28)
                self.assertIn("--continue-at",args)
                self.assertEqual(part.read_bytes(),payload[:4])
                with part.open("ab") as f:
                    f.write(payload[4:])
                return SimpleNamespace(returncode=0)
            with patch("experiments.v2_acquire.subprocess.run",side_effect=transfer):
                for _ in range(2):
                    fetch(path,sha256(payload).hexdigest(),"https://example.invalid/archive")
            self.assertEqual(path.read_bytes(),payload)
            self.assertEqual(len(calls),2)
            self.assertEqual(len(list(path.parent.glob("*.invalid-*"))),1)


class TransferFixture(unittest.TestCase):
    def test_two_stage_selection_and_test_freeze(self):
        import contextlib
        import io
        import json
        import numpy as np
        from unittest.mock import patch
        from experiments import kth_v2 as cli
        from experiments.v2_kit import audit
        from experiments.registry import save, sha
        from src.kth.data import Clips
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = [dict(split=s,action=a,scenario=1,recording=s+str(a),start=i*31) for
                    s in ("train","validation","test") for a in range(6) for i in range(2)]
            save(root/"clips.json",meta)
            np.random.default_rng(103).integers(0,256,(len(meta),16,64,64),dtype=np.uint8).tofile(root/"clips.bin")
            save(root/"prepared.json",dict(files={k:sha(root/k) for k in ("clips.json","clips.bin")}))
            dataset = Clips(64,root)
            cfg = read(cli.SETTINGS)
            cfg.update(budgets=[2,4],batch=4,gallery_every=1,retain_every=2,checkpoint_every=2)
            save(root/"config.json",cfg)
            nets,records = {},{}
            for i,role in enumerate(("encoder","evaluator")):
                torch.manual_seed(41+i)
                folder = root/role
                folder.mkdir()
                net = ActionNet().eval().requires_grad_(False)
                store(folder/"weights.pt",net.state_dict())
                record = dict(weights_sha256=sha(folder/"weights.pt"))
                save(folder/"record.json",record)
                records[role],nets[role] = (record,folder),net
            splits = []
            def score(model,c,split,n):
                splits.append(split)
                return dict(split=split,selection_score=1.)
            runs = root/"runs"
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.multiple(cli,ROOT_RUNS=runs, CACHE=root, SETTINGS=root/"config.json",
                    Clips=lambda size:dataset,prepare=lambda:None,prepare_networks=lambda *args:(nets,records),
                    Evaluation=lambda *args:score))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                for command,budget in (("train",2),("train",4),("export",4),("finish",4)):
                    if command=="finish":
                        self.assertNotIn("test",splits)
                    with patch("sys.argv",["v2",command,"--device","cpu","--budget",str(budget)]):
                        cli.main()
                self.assertIn("test",splits)
                with patch("sys.argv",["v2","finish","--device","cpu","--budget","2"]):
                    with self.assertRaisesRegex(ValueError,"already been frozen"):
                        cli.main()
            for p in runs.glob("*/manifest.json"):
                self.assertEqual(read(p)["attempt"],1)
            result = audit(next(runs.glob("*-test.zip")))
            self.assertLess(max(result["gallery_rms_gray_levels"].values()),1.)
