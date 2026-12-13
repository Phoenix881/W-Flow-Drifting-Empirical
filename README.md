# W-Flow and Drifting for one-step generative modeling

**Karim Abilgaziyev · Department of Mathematics, Hong Kong Baptist University**

[Research paper](report/main.pdf) · [Executed notebook](WFlow_Experimental_Study.ipynb) · [Results and tables](results/m6/README.md) · [Website guide](docs/demo.md) · [Method references](references/source-audit.md)

A generator can assign a point to the nearest rare cluster while placing it far from any plausible example. How often do two one-step generators recover the right probability **and** put samples close to a rare mode?

This study compares W-Flow and Drifting on controlled Gaussian mixtures, handwritten digits and short videos. W-Flow moves samples using the difference between two entropy-regularized transport maps. Drifting combines attraction to data with repulsion between generated samples. Both learn a network that transforms Gaussian noise into an entire sample in one forward pass.

![Eight-mode Gaussian targets and outputs from the two generators](results/m3/figures/01-distributions.png)

## Findings

- **Rare modes.** At 1% minority mass in two dimensions, W-Flow recovered 50.4% of the reference mass inside the minority distance gates. Drifting recovered 30.5%. W-Flow also assigned 1.633% of all draws to the minority centers. At 128 dimensions the gated ordering reversed. At 0.1% in two dimensions, zero W-Flow minority assignments passed the gate across three seeds.
- **Compute.** In the 2D, 1%, batch-64 comparison, one training update took 4.34 ms for W-Flow and 0.60 ms for Drifting. Both had similar inference latency within each visual study.
- **Visual generation.** The 54 synthetic runs cover 27 matched pairs with three training seeds per condition. Each visual comparison uses one paired seed. The two V2 studies each ran for 100,000 updates per method. We selected one shared EMA checkpoint per study by mean validation score.

| Official test measure, lower is better | W-Flow | Drifting |
|---|---:|---:|
| MNIST reader-feature Fréchet distance at 95k, 10,000 draws | 8.595 | 7.206 |
| MNIST predicted class total variation | 0.0531 | 0.0332 |
| KTH composite at 90k, 240 draws | 0.19257 | 0.17335 |
| KTH predicted class total variation | 0.1417 | 0.1208 |

Independent readers predict classes from the outputs. The video models show motion, ambiguous actions, excessive brightness and more flicker than real clips. Human recognition remains unverified. [KTH test results and temporal controls](results/m6/kth-test/README.md)

| W-Flow | Drifting |
|:---:|:---:|
| ![W-Flow digit samples](results/m6/figures/mnist-95000-wflow.png) | ![Drifting digit samples](results/m6/figures/mnist-95000-drifting.png) |
| ![W-Flow generated video grid](results/m6/figures/kth-90000-wflow.gif) | ![Drifting generated video grid](results/m6/figures/kth-90000-drifting.gif) |

## Run the laboratory

The repository includes inference weights, independent readers and recorded measurements. The verified platform is Apple Silicon, macOS 15 or newer, with native ARM64 Python 3.14 on PATH. Open a terminal in the repository root. Setup installs the [locked packages](requirements-demo.txt) in an isolated environment and requires internet on first use.

~~~sh
./demo.sh setup
./demo.sh
~~~

Open [127.0.0.1:7860](http://127.0.0.1:7860). Use Ctrl-C to stop. If a ZIP extractor dropped execute permissions, run `sh demo.sh setup` followed by `sh demo.sh`. The app uses CPU inference and can run offline after setup. It requires no raw dataset or training. [Controls and supported checkpoints](docs/demo.md)

## Read or rerun the notebook

The notebook has embedded results. For live inference, first complete demo setup, then open the notebook from this directory in JupyterLab with a Python kernel and IPython. Choose **Run All**. The cells verify the recorded evidence, recompute summaries and model choices, and use the local demo interpreter for six small inference examples. The website can stay stopped.

For a separate Jupyter installation, run the following from the root.

~~~sh
python3.14 -m venv .venv/notebook
.venv/notebook/bin/python -m pip install jupyterlab
.venv/notebook/bin/jupyter lab WFlow_Experimental_Study.ipynb
~~~

## Verify and reproduce

~~~sh
shasum -a 256 -c SHA256SUMS
.venv/demo/bin/python -m unittest -v tests.test_m7 tests.test_demo tests.test_local_training.LocalQueue.test_production_website_routes
~~~

The checksum list covers the initial public snapshot. The tests exercise model loading, deterministic replay, classification, media exports, the dashboard and HTTP routes. The optional local KTH footage test skips in this distribution.

- [Study design](results/m3/protocol.md), [seed-level results](results/m3/tables/runs.csv) and [training costs](results/m6/evidence.json) document the comparisons. The historical records include original run IDs and hashes. The public inference archives use their own checksums. [Model provenance](models/README.md)
- [Source code](src/), [experiment runners](experiments/), [settings](configs/) and [tests](tests/) support examination of the methods and separate research runs. [Reproduction and training](docs/training.md)
- [Report source](report/main.tex) and [figure script](report/figures.py) reproduce the paper from recorded outputs. In a working copy, run `.venv/demo/bin/python report/figures.py` to replace the panels, then `(cd report && tectonic main.tex)` with Tectonic 0.17.0 and its TeX resources.

## Credits and data

Based on [Han et al., One-Step Generative Modeling via Wasserstein Gradient Flows](https://arxiv.org/abs/2605.11755v2) and [Deng et al., Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770v3). See the [bibliography](report/references.bib) for the full references.

MNIST is credited to LeCun and colleagues. The KTH Actions dataset is credited to Schuldt, Laptev and Caputo (ICPR 2004). KTH provides its recordings for non-commercial use and requests citation. Obtain source recordings directly from [KTH](https://www.csc.kth.se/cvap/actions/). The video galleries above show generated clips.
