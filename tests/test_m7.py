"""Final lab and evidence checks. All model calls are inference only."""
import base64
from collections import Counter
from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import patch

from PIL import Image
import torch

from app.catalog import discover
from app.inference import Inference
from app.readers import LABELS, Readers, predictions, references
from app.results import dashboard
from src.mnist.models import DigitReader
from src.visual_v2.models import ActionNet


class FinalLabs(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.models = discover()
        cls.engine = Inference(cls.models)

    def test_thresholds_include_uncertain_samples(self):
        for lab, boundary in (("video", .7), ("image", .8)):
            n = len(LABELS[lab])
            prob = torch.tensor([boundary-.0001, boundary+.0001], dtype=torch.float64)
            probs = ((1-prob[:, None])/(n-1)).expand(2,n).clone()
            probs[:,0] = prob
            result = predictions(lab, probs.log())
            self.assertEqual([v["uncertain"] for v in result["samples"]], [True, False])
            self.assertEqual(result["uncertain_count"], 1)
            self.assertEqual(result["counts"][LABELS[lab][0]], 2)
            self.assertEqual(len(result["counts"]), n)

    def test_corrupt_reader_does_not_fabricate_predictions(self):
        with patch("app.readers.reader_weights", return_value=b"bad"):
            response = Readers({}).classify("video", torch.zeros(1,16,64,64))
        self.assertEqual(set(response), {"error"})

    def test_references(self):
        try:
            clips = list(references())
        except FileNotFoundError:
            self.skipTest("Original validation recordings are distributed by KTH")
        self.assertEqual(tuple(k for k, _ in clips), LABELS["video"])
        for _, raw in clips:
            with Image.open(BytesIO(raw)) as gif:
                self.assertEqual((gif.n_frames, gif.info["duration"]), (16, 80))

    def test_dashboard_reports(self):
        data = dashboard()
        self.assertEqual(len(data["convergence"]), 16)
        reports = data["visual"]
        self.assertEqual(len(reports["images"]), 8)
        self.assertEqual([r["split"] for r in reports["videos"]], ["validation"]*2 + ["test"]*2)
        for r in reports["images"] + reports["videos"]:
            if r["step"] < 90000:
                continue
            match = [m for m in self.models.values() if m.step == r["step"] and m.split == r["split"]
                     and m.config["method"] == r["method"]]
            if match:
                self.assertEqual(match[0].frozen, r["frozen"])

    @skipUnless(find_spec("gradio"), "Use the demo environment for HTTP tests")
    @torch.inference_mode()
    def test_native_tensors_and_maximum_batches(self):
        from fastapi.testclient import TestClient
        from app.main import create_app
        with TestClient(create_app()) as client:
            self.assertIn(len(client.get("/lab-api/references").json()), (0, 6))
            for lab, count, step in (("image",64,95000), ("video",8,90000)):
                pair = [m for m in self.models.values() if m.lab == lab and m.preferred]
                self.assertEqual([m.step for m in pair], [step,step])
                self.assertTrue(all(m.split == "test" and m.weights[0] == "ema" for m in pair))
                payload = dict(ids=[m.id for m in pair], seed=4226, count=count, device="cpu", weights="ema")
                response = client.post("/lab-api/generate", json=payload)
                self.assertEqual(response.status_code, 200, response.text[:100])
                series = response.json()["series"]
                self.assertEqual(len(series), 2)
                for entry, item in zip(pair, series):
                    draws, stats = self.engine.generate(entry, 4226, count, "ema")
                    self.assertEqual(stats["sample_sha256"], item["sample_sha256"])
                    pred = item["predictions"]
                    net = Readers(self.models).load(lab)
                    self.assertIsInstance(net, DigitReader if lab == "image" else ActionNet)
                    if lab == "video":
                        self.assertEqual(pred["reader_sha256"], entry.config["assets"]["evaluator"])
                        logits = net.head(net.maps(draws)[-1])
                    else:
                        logits = net.head(net.features(draws))
                    conf, ids = logits.softmax(1).max(1)
                    labels = [LABELS[lab][i] for i in ids.tolist()]
                    self.assertEqual(len(item["items"]),count)
                    self.assertEqual([p["label"] for p in pred["samples"]], labels)
                    self.assertEqual(Counter(pred["counts"]), Counter(labels))
                    self.assertEqual([p["confidence"] for p in pred["samples"]], conf.tolist())
                    self.assertEqual(pred["uncertain_count"], int((conf < pred["threshold"]).sum()))
                    self.assertGreater(pred["classifier_ms"], 0)
                    self.assertGreater(item["forward_ms"], 0)
                    for i, sample in enumerate(item["items"]):
                        key = "gif" if lab == "video" else "image"
                        with Image.open(BytesIO(base64.b64decode(sample[key].split(",")[1]))) as im:
                            self.assertEqual(im.size, (64,64) if lab == "video" else (28,28))
                            self.assertEqual(im.n_frames, draws.shape[1])
                            for frame in range(im.n_frames):
                                im.seek(frame)
                                expected = (255*draws[i,frame]).round().byte().numpy()
                                self.assertEqual(im.convert("L").tobytes(), expected.tobytes())
