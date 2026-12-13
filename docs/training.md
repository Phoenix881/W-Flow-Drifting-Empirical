# Reproduction guide

For independent analysis of the reported findings, start with the [executed notebook](../WFlow_Experimental_Study.ipynb) or [results](../results/m6/README.md). These use fixed historical measurements. The app and notebook use the [included checkpoints](../models/README.md).

## Rebuild figures

From the repository root after demo setup, run the following in a working copy. The first command writes a new figure directory. The second replaces the paper panels.

~~~sh
.venv/demo/bin/python -m experiments.m3_figures --data results/m3/tables --out results/m3-rebuilt/figures
.venv/demo/bin/python report/figures.py
~~~

## Separate training runs

Training requires substantial compute. Use a fresh checkout for these commands. On Apple Silicon install native Python 3.14. The training environment has a separate lock from the website. Setup for the video code includes the shared packages and FFmpeg.

~~~sh
./v2.sh setup
.venv/bin/python -m experiments.run dry-run --suite m3-core
~~~

For the 54-run synthetic study, the sampler generates its own data. Inspect the [frozen protocol](../results/m3/protocol.md) and [configuration](../configs/suites.json). Run or resume with the same command.

~~~sh
.venv/bin/python -m experiments.run run --suite m3-core --root results/m3-rerun --max-seconds 3600
~~~

For MNIST, the acquisition and preparation code verifies the source files and constructs the splits. The first command prepares data and the reader. The next two start the original and V2 studies respectively.

~~~sh
./mnist.sh prepare
./mnist.sh train
.venv/bin/python -m experiments.mnist_v2 production --device mps
~~~

For KTH, consult the [dataset terms](https://www.csc.kth.se/cvap/actions/) and allow at least 8 GiB for data and outputs. Preparation downloads the six archives, builds subject-disjoint clips and prepares the supervised networks. The second command requests the first 5,000 updates per method.

~~~sh
./v2.sh prepare
./v2.sh train --budget 5000
./v2.sh status
~~~

The visual commands start new runs. The published 100k studies used staged continuations and validation selection. The original KTH W-Flow run resumed from 3,000 after a solver failure at 3,250. See the [recovery details](kth-recovery.md) and [recorded comparisons](../results/m6/README.md). Historical transfer and recovery utilities require operator archives from those runs. The compact public models support inference only. Backend nondeterminism, source revisions and machine-dependent timings can affect a new run.
