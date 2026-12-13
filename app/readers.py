"""Independent CPU classifiers and the six fixed KTH validation references."""
import hashlib
import io
import logging
from functools import lru_cache
from time import perf_counter
from zipfile import BadZipFile

import torch

from app.catalog import Artifact, KTH, M4
from experiments.configuration import ROOT, read
from src.kth.data import ACTIONS, SUBJECTS
from src.mnist.models import DigitReader
from src.visual_v2.models import ActionNet


# Identical to the evaluator members of the verified official exports.
DIGESTS = {
    "image": "7c872b84b68edb88cd1537f8c8dd742fb00dbad5417feadec3d6d4c9e02fadbd",
    "video": "fa9aad1d69e8d041cc99e9729f51a1560e54b4883bc9171708fac68310def302",
}
LABELS = {"image": tuple(map(str, range(10))), "video": ACTIONS}
THRESHOLDS = {"image": .8, "video": .7}


def reader_weights(lab, catalog):
    # A demo transfer may have the registered exports without the large training bundles.
    member = "assets/reader.pt" if lab == "image" else "assets/evaluator/weights.pt"
    for model in catalog.values():
        if model.lab == lab and model.variant.startswith("local-") and model.split == "test":
            cp = model.checkpoint
            return Artifact(cp.path, member, cp.checksum).read()
    if lab == "image":
        return (ROOT / M4 / "reader.pt").read_bytes()
    return (ROOT / read(ROOT / "models/catalog.json")["video"]["bundle"] / member).read_bytes()


def predictions(lab, logits):
    labels, threshold = LABELS[lab], THRESHOLDS[lab]
    if logits.ndim != 2 or logits.shape[1] != len(labels) or not torch.isfinite(logits).all():
        raise ValueError("Invalid classifier output")
    confidence, top = logits.softmax(1).max(1)
    uncertain = confidence < threshold
    samples = [dict(label=labels[i], confidence=float(p), uncertain=bool(low))
               for i, p, low in zip(top.tolist(), confidence, uncertain)]
    return dict(samples=samples, threshold=threshold, uncertain_count=int(uncertain.sum()),
                counts=dict(zip(labels, top.bincount(minlength=len(labels)).tolist())))


class Readers:
    def __init__(self, catalog):
        self.catalog = catalog
        self.load = lru_cache(maxsize=2)(self._load)

    def _load(self, lab):
        raw = reader_weights(lab, self.catalog)
        if hashlib.sha256(raw).hexdigest() != DIGESTS[lab]:
            raise ValueError("Independent reader checksum mismatch")
        model = DigitReader() if lab == "image" else ActionNet(20)
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
        return model.eval().requires_grad_(False)

    @torch.inference_mode()
    def classify(self, lab, draws):
        start = perf_counter()
        try:
            model = self.load(lab)
            ready = perf_counter()
            result = predictions(lab, model(draws))
        except (OSError, KeyError, ValueError, RuntimeError, BadZipFile) as exc:
            logging.warning("Independent %s reader unavailable: %s", lab, exc)
            return {"error": "Independent classifier unavailable. Check the verified evaluator weights."}
        return dict(**result, classifier_ms=1000*(perf_counter()-ready),
                    prepare_ms=1000*(ready-start), reader_sha256=DIGESTS[lab])


def references(root=ROOT):
    """Expose only verified real validation GIFs, never the blinded key or test files."""
    records = read(root / "app/assets/references.json")
    base = root / KTH / "pilots/resize-groups/blinded"
    if len(records) != len(ACTIONS):
        raise ValueError("Expected one validation reference per action")
    for i, (action, row) in enumerate(zip(ACTIONS, records)):
        person = row["person"]
        if (row["split"] != "validation" or person not in SUBJECTS["validation"]
                or row["action"] != i or row["recording"] != f"person{person:02d}_{action}_d{row['scenario']}"):
            raise ValueError("KTH validation label mismatch")
        clip = Artifact(base / row["file"], checksum=row["sha256"])
        yield action, clip.read()
