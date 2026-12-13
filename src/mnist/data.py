"""Verified MNIST IDX intake and split-local class sampling on CPU."""
import gzip
import hashlib
import math
import shutil
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

from experiments.configuration import ROOT, read
from experiments.registry import atomic, lock, save, sha
from src.mnist.models import DigitReader, representation

CACHE = ROOT / "data/mnist"
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
ARCHIVES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def indices(labels):
    rng = torch.Generator().manual_seed(4226)
    groups = [torch.where(labels == i)[0] for i in range(10)]
    shuffled = [g[torch.randperm(len(g), generator=rng)] for g in groups]
    return torch.cat([g[500:] for g in shuffled]), torch.cat([g[:500] for g in shuffled])


class Partition:
    def __init__(self, images, labels):
        self.images, self.labels = images, labels
        self.groups = [torch.where(labels == digit)[0] for digit in range(10)]
        self.sizes = torch.tensor([len(g) for g in self.groups])
        if self.sizes.min() == 0:
            raise ValueError("Each MNIST partition needs all ten digits")
        self.table = torch.nn.utils.rnn.pad_sequence(self.groups, batch_first=True)

    def pixels(self, ids):
        return self.images[ids].unsqueeze(1).float().div_(255)

    def draw(self, n, prior, rng):
        digits = torch.multinomial(prior, n, replacement=True, generator=rng)
        offsets = (torch.rand(n, generator=rng) * self.sizes[digits]).long()
        return self.pixels(self.table[digits, offsets]), digits

    def balanced_reference(self, n, rng):
        if n % 10:
            raise ValueError("Balanced evaluation needs a multiple of ten")
        subsets = []
        for group in self.groups:
            count = n // 10
            draws = [group[torch.randperm(len(group), generator=rng)]
                     for _ in range(math.ceil(count / len(group)))]
            subsets.append(torch.cat(draws)[:count])
        return torch.cat(subsets)[torch.randperm(n, generator=rng)]


def decode(path, count, image):
    raw = gzip.decompress(path.read_bytes())
    magic, actual = struct.unpack_from(">II", raw)
    offset = 16 if image else 8
    if (magic != (2051 if image else 2049) or actual != count or
            image and struct.unpack_from(">II", raw, 8) != (28, 28)):
        raise ValueError(f"Unexpected IDX header in {path}")
    array = np.frombuffer(raw, np.uint8, offset=offset).copy()
    if not image and array.max() > 9:
        raise ValueError("Invalid MNIST digit")
    return torch.from_numpy(array.reshape((count, 28, 28) if image else (count,)))


def classify(reader, part):
    confusion = torch.zeros(10, 10, dtype=torch.long)
    accepted = correct_accepted = 0
    with torch.inference_mode():
        for ids in torch.arange(len(part.labels)).split(128):
            probs = reader(part.pixels(ids)).softmax(1)
            confidence, guess = probs.max(1)
            truth = part.labels[ids].long()
            confusion += (10 * truth + guess).bincount(minlength=100).reshape(10, 10)
            accepted += int((confidence >= .8).sum())
            correct_accepted += int(((confidence >= .8) & (guess == truth)).sum())
    return dict(n=len(part.labels), accuracy=int(confusion.trace()) / len(part.labels),
                confusion_true_by_pred=confusion.tolist(), recall=(confusion.diag()/confusion.sum(1)).tolist(),
                accepted_at_point8=accepted, accuracy_among_accepted=correct_accepted / accepted if accepted else None)


def load_parts(root, names):
    arrays = torch.load(root / "dataset.pt", weights_only=True, mmap=True)
    parts = {}
    for name in names:
        if name == "test":
            parts[name] = Partition(arrays["test_images"], arrays["test_labels"])
        else:
            ids = arrays[name]
            parts[name] = Partition(arrays["images"][ids], arrays["labels"][ids])
    return parts


def verify(root=CACHE):
    manifest = read(root / "prepared.json")
    for name in ("dataset.pt", "reader.pt"):
        if sha(root / name) != manifest["files"][name]:
            raise ValueError(f"Prepared asset checksum failed: {name}")
    return manifest


def prepare(root=CACHE):
    with lock(root):
        if (root / "prepared.json").exists():
            return verify(root)
        torch.set_num_threads(2)
        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        sources, arrays = {}, []
        for name, checksum in ARCHIVES.items():
            path = raw / name
            if not path.exists():
                def fetch(out):
                    with urllib.request.urlopen(BASE + name, timeout=60) as response:
                        shutil.copyfileobj(response, out)
                atomic(path, fetch)
            if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Bad archive {path}. Move the damaged file aside and rerun prepare.")
            sources[name] = sha(path)
            arrays.append(decode(path, 60000 if name.startswith("train") else 10000, "images" in name))
        images, labels, test_images, test_labels = arrays
        train, validation = indices(labels)
        atomic(root/"dataset.pt", lambda f: torch.save(dict(images=images, labels=labels,
               test_images=test_images, test_labels=test_labels, train=train, validation=validation), f))
        part = Partition(images[train], labels[train])
        rng = torch.Generator().manual_seed(921)
        torch.manual_seed(922)
        reader = DigitReader()
        optimizer = torch.optim.Adam(reader.parameters(), lr=.001)
        for _ in range(4):
            for ids in torch.randperm(len(train), generator=rng).split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(reader(part.pixels(ids)), part.labels[ids].long())
                loss.backward()
                optimizer.step()
        reader.eval()
        score = classify(reader, Partition(images[validation], labels[validation]))
        if score["accuracy"] < .95:
            raise ValueError(f"Independent reader below 95% validation gate: {score['accuracy']}")
        atomic(root/"reader.pt", lambda f: torch.save(reader.state_dict(), f))
        samples, _ = part.draw(512, torch.ones(10), torch.Generator().manual_seed(923))
        a, b = representation(samples).chunk(2)
        scale = (.5 * (a-b).square().sum(1)).median().item()
        result = dict(version=1, source=BASE, raw_sha256=sources, counts=[len(train),len(validation),len(test_labels)],
                      split_index_sha256={k:hashlib.sha256(v.numpy().tobytes()).hexdigest()
                                         for k,v in (("train",train),("validation",validation))},
                      calibration_median_half_squared=scale, reader_validation=score,
                      preparation_code={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("models.py"))},
                      files={name:sha(root/name) for name in ("dataset.pt","reader.pt")})
        save(root/"prepared.json", result)
        return result


if __name__ == "__main__":
    print(prepare())
