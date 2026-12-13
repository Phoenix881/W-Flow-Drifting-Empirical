"""Bounded Phase 1 tests with the recorded artifacts. No training or dataset preparation."""
import base64
from dataclasses import replace
import hashlib
from importlib.util import find_spec
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from app.catalog import Artifact, discover
from app.inference import Inference, validate_request
from app.results import dashboard
from src.kth.model import generate as kth_generate
from src.visual_v2.resize import load_generator as load_kth


class RecordedDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.entries = discover()
        cls.inference = Inference(cls.entries)
        if not cls.entries:
            raise unittest.SkipTest("Install the documented local demo artifacts")

    def models(self, variant, **conditions):
        return sorted((m for m in self.entries.values() if m.variant == variant and
                       all(m.config[key] == value for key, value in conditions.items())),
                      key=lambda m:m.config["method"])

    def test_synthetic_and_results(self):
        data = dashboard()
        self.assertEqual((data["runs"], data["pairs"], len(data["figures"])), (54,27,6))
        self.assertEqual(data["seeds"],[11,22,33])
        self.assertTrue(all(r["n_seeds"]=="3" for r in data["summaries"] if r["metric"]=="recovery"))
        self.assertTrue(any(r["comparison"]=="training_seconds" for r in data["budgets"]))
        snapshots = self.models("m3", dimension=128, batch=64, seed_id=11, minority_mass=.01)
        if not snapshots:
            self.skipTest("Frozen M3 archive ZIPs are unavailable")
        self.assertEqual([100, 4500, 9000], sorted({m.step for m in snapshots}))
        pair = [m for m in snapshots if m.step == 9000]
        self.assertEqual(len(pair),2)
        for m in pair:
            samples,_ = self.inference.generate(m,4226,64,"ordinary")
            self.assertEqual(samples.shape,(64,128))
            self.assertEqual(int(m.frozen["n"]),200000)

    def assert_image_replay(self, variant):
        models = self.models(variant)
        if not models:
            self.skipTest(f"{variant} checkpoints are unavailable")
        self.assertEqual(len(models),2)
        for m in models:
            for weights in m.weights:
                a,_ = self.inference.generate(m,4226,4,weights)
                b,_ = self.inference.generate(m,4226,4,weights)
                c,_ = self.inference.generate(m,4227,4,weights)
                self.assertTrue(torch.equal(a,b))
                self.assertFalse(torch.equal(a,c))
                self.assertEqual(a.shape,(4,1,28,28))
            report = m.frozen.get("result",m.frozen)
            self.assertEqual((report["split"],report["n"]),("test",10000))

    def test_original_images_repeat_seed_and_change_draws(self):
        self.assert_image_replay("m4")

    def test_v2_images_repeat_seed_and_change_draws(self):
        self.assert_image_replay("mnist-v2")

    def test_kth_selected_matches_reference_and_exports(self):
        from app.rendering import video
        pair = [m for m in self.entries.values() if m.lab == "video" and m.preferred]
        self.assertEqual(len(pair),2)
        for m in pair:
            self.assertEqual((m.config["phase"],m.split),("production","test"))
            samples,_ = self.inference.generate(m,4226,2,"ema")
            reference = kth_generate(load_kth(m.checkpoint.checkpoint()),2,4226)
            torch.testing.assert_close(samples,reference,rtol=0,atol=0)
            encoded = video(samples,*m.timing)
            gif = Image.open(io.BytesIO(base64.b64decode(encoded["gif"].split(",",1)[1])))
            self.assertEqual((gif.size,gif.n_frames,gif.info["duration"]),((128,64),16,80))
            if "video" in encoded:
                self.assertEqual(base64.b64decode(encoded["video"].split(",",1)[1])[4:8],b"ftyp")

    def test_bad_requests_and_corrupt_artifact(self):
        pair = self.models("m4")
        if not pair:
            self.skipTest("M4 checkpoints are unavailable")
        a,b = pair
        unmatched = replace(b,id="unmatched",step=b.step+1)
        catalog = {**self.entries, unmatched.id:unmatched}
        request = dict(ids=[a.id,b.id],seed=4226,count=16,device="cpu",weights="ordinary")
        validate_request(request,catalog)
        for changes in (dict(count=65),dict(seed=True),dict(device="mps"),dict(weights="ema"),
                        dict(ids=[a.id,a.id]),dict(ids=[a.id,"missing"]),dict(ids=[a.id,unmatched.id])):
            with self.assertRaises(ValueError):
                validate_request({**request,**changes},catalog)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"damaged.pt"
            path.write_bytes(b"bad weights")
            broken = replace(a,checkpoint=Artifact(path,checksum=hashlib.sha256(b"expected").hexdigest()))
            with self.assertRaisesRegex(ValueError,"checksum"):
                Inference({broken.id:broken}).generate(broken,4226,2,"ordinary")

    @unittest.skipUnless(find_spec("gradio"),"Install the isolated demo requirements for web tests")
    def test_web_routes_and_missing_video(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import create_app
        pair = self.models("m4")
        if not pair:
            self.skipTest("M4 checkpoints are unavailable")
        catalog={k:v for k,v in self.entries.items() if v.lab!="video"}
        with patch("app.main.discover",return_value=catalog), TestClient(create_app()) as client:
            self.assertEqual(client.get("/").status_code,200)
            self.assertEqual(client.get("/lab-assets/site.js").status_code,200)
            self.assertEqual(client.get("/lab-api/results").json()["runs"],54)
            self.assertFalse(any(r["lab"]=="video" for r in client.get("/lab-api/catalog").json()["models"]))
            self.assertEqual(client.get("/gradio_api/file=README.md").status_code,404)
            self.assertEqual(client.get("/lab-api/evidence/unknown").status_code,404)
            payload=dict(ids=[m.id for m in pair],seed=4226,count=4,device="cpu",weights="ordinary")
            response=client.post("/lab-api/generate",json=payload)
            self.assertEqual(response.status_code,200,response.text[:200])
            self.assertEqual(len(response.json()["series"]),2)
            self.assertEqual(client.post("/lab-api/generate",json={**payload,"count":65}).status_code,400)
            self.assertEqual(client.post("/lab-api/generate",json=payload,headers={"origin":"https://example.org"}).status_code,403)
