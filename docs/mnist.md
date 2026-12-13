> Historical kit instructions. The commands below assume the original standalone training kit. For the public repository, use the [reproduction guide](training.md).

# Run the balanced MNIST comparison on a second Mac

Use macOS 14 or later on Apple Silicon, a native terminal, Git (Apple Command Line Tools) and Python 3.14. The locked PyTorch wheel targets macOS 14+ on arm64. The verified development system used CPython 3.14.10, macOS 15.5 and the pinned FP32 PyTorch build. The training Mac needs internet for first setup and preparation, 2 GiB free at setup and 1 GiB free before training. On a 16 GB machine run one queue at a time.

**Transfer to the training Mac.** From the development checkout run `./mnist.sh pack` and copy the printed `mnist-training-kit.zip` to the other Mac. Extract it with `unzip mnist-training-kit.zip` and `cd mnist-training`. A complete checkout with the same files also works.

**On the training Mac**, run these commands in order. Setup verifies dependencies, the active GPU and FP32 distance/reduction/gradient operations. Preparation downloads four small archives, verifies their hashes, caches the splits, and fits the frozen evaluator on CPU. The queue prints resolved run IDs, trains both methods serially, evaluates the checkpoints and writes the figures. Keep the Mac plugged in with the lid open.

```sh
./mnist.sh setup
./mnist.sh prepare
caffeinate -i ./mnist.sh train
./mnist.sh export
```

Use `./mnist.sh status` in another terminal for the last committed step and any error. Ctrl-C stops at an update boundary. Repeat the same training command to resume. A hard stop can lose updates since the last checkpoint. Completed runs and report artifacts are verified on relaunch. Keep the same kit, environment, backend and prepared cache when resuming. `./mnist.sh plan` resolves the queue without starting it. `./mnist.sh pilot` runs an optional local 200-update pair. `./mnist.sh evaluate` finishes missing final reports and regenerates the comparison from completed runs.

If MPS is unavailable, setup explains the failed check. To deliberately use CPU, add `--device cpu` to setup, plan, pilot, train, evaluate and export. CPU has separate run IDs. Preparation and status are device-independent. If the source mirror is unavailable, rerun prepare after connectivity returns or supply the verified original gzip files under `data/mnist/raw/`. Keep any failed run directory and inspect its manifest and console error before retrying a terminal failure. Checkpoints from completed runs load on CPU for inference.

**Transfer back.** Export prints the ZIP path and SHA-256. Copy the ZIP, compare `shasum -a 256 path/to/pair-….zip` with that digest, and unzip in a fresh folder. Each run ID contains a portable generator, both retained training checkpoints, metrics, manifest, configuration, fixed gallery and report. The archive also carries the evaluator, dataset provenance, code snapshot, paired figures, comparison table and a per-file checksum index. Raw MNIST stays in the local cache. The two final reports identify the official test split. Pilot exports use `./mnist.sh export --phase pilot` and carry validation results.

From a checkout with the pinned environment, inference requires only one extracted generator file. The returned tensor is on CPU with shape `[count,1,28,28]`, in grayscale range [0,1]. Use a recorded seed for reproduction and choose a new seed for fresh samples.

```python
from src.mnist.inference import generate, load_generator

model = load_generator("unpacked/RUN_ID/generator.pt", device="cpu")
images = generate(model, count=64, seed=4226)
```
