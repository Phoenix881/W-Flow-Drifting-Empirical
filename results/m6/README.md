# W-Flow and Drifting under finite compute

**Integrated results · 13 December 2026 HKT**

**Main finding.** Across 27 matched synthetic pairs, W-Flow showed no consistent advantage in recovering rare probabilities. At a 1% target, it placed more samples near rare centers but overestimated their probability more than Drifting. At 0.1%, all its rare assignments failed the distance check. Both generators sample in one forward pass. Drifting trained faster in the measured comparisons.

**Evidence strength.** M3 has three training seeds per condition. The balanced digit and six-action video comparisons each have **one paired seed per study**. Both V2 studies reached 100,000 updates per method. The selected MNIST models have official test results. The [official KTH test](kth-test/README.md) uses held-out subjects. Its moving silhouettes do not establish recognizable actions.

Throughout, paired entries give **W-Flow / Drifting**. Lower distances and total variation (TV) are better. Recovery is best at 1. TV is half the sum of absolute probability errors across all modes or predicted classes.

## What was compared

Each pair shared architecture, initialization scheme, real sampling prior, representation, update budget and Adam settings. Generators received Gaussian noise alone. Labels supported sampling, evaluation and supervised training of frozen V2 feature extractors. Evaluators had independent weights. The [source audit](../../references/source-audit.md) maps both objectives. Shared pilot choices preceded production. The [M3 pilot](../m3/pilot-review/README.md) informed the common budget, and V2 pilots informed the architecture and feature groups. Pilot runs are excluded from the production estimates.

- **W-Flow** (Han et al., §§3.3–3.4). Solve two balanced entropic transport problems from query features $X$ to real $Y$ and independently generated $X'$ with half squared Euclidean cost. With $B$ uniform queries, the field is $V=B(P_+Y-P_-X')$. Regress $X$ toward the detached $X+V$ by summing squared errors over coordinates and averaging over queries. Gradients pass through the query encoder. The second generator batch and both plans are detached.
- **Drifting** (Deng et al., §3 and Appendix A.6). Reuse detached queries as negatives, excluding self matches. Combine row and column softmaxes of negative Euclidean distance by geometric mean. Weight attraction and repulsion by the opposite affinity mass. Sum RMS-normalized fields at normalized temperatures 0.02, 0.05 and 0.2 in a detached regression target.

## RQ1 · Does W-Flow recover rare modes better?

**No consistent advantage.** M3 used eight Gaussians on a radius-4 ring, component SD 0.35. Modes 6 and 7 shared mass $m$ equally, the other six split the remainder. A 128-dimensional latent fed three 128-unit SiLU layers. Adam used 0.001. W-Flow used raw coordinates, $\varepsilon=1$ and 80 Sinkhorn iterations. Nine cells × seeds 11, 22, 33 × two methods gave 54 frozen runs of 9,000 updates. Each final comparison used 200,000 generated and 200,000 independent matched real draws per run.

Assign each draw to its nearest center in the first two coordinates. **Raw recovery** is assigned minority fraction divided by $m$. **Gated recovery** is the fraction of *all* draws assigned to a minority center and within radius $0.35\sqrt{-2\log 0.01}\approx1.062$, divided by the equivalent real fraction. Rejection covers all modes. Estimates are means, with ± denoting sample SD across seeds. Paired differences are calculated within seed.

| $m$, 2D, batch 64 | Raw W | Raw D | Gated W | Gated D | Rejected W / D |
|---|---:|---:|---:|---:|---:|
| 25% | 1.014 ± .024 | 1.054 ± .005 | .691 ± .014 | .917 ± .014 | 33.8% / 13.1% |
| 5% | 1.088 ± .095 | 1.139 ± .031 | .486 ± .037 | .658 ± .057 | 31.1% / 14.7% |
| 1% | 1.633 ± .142 | 1.171 ± .378 | .504 ± .106 | .305 ± .043 | 31.8% / 14.6% |
| 0.1% | .162 ± .219 | 1.392 ± .973 | .000 ± .000 | .117 ± .153 | 31.2% / 14.1% |

At 1%, the paired gated difference was +.199 ± .124. Mean absolute raw errors were .633 / .318 percentage points, a paired difference of +.315 ± .151 points. Conditioning on accepted draws alone gives recoveries .731 / .354 and hides rejection. At 0.1%, both methods populated 8/8 modes, but only 6.3 / 7.3 reached half their target on average. Accepted minority counts by seed were **0, 0, 0 / 11, 0, 53**. For 0 of 200,000 the Wilson 95% upper bound is .00192% per trained model. This allows nonzero true mass.

[Distributions](../m3/figures/01-distributions.png) · [Imbalance](../m3/figures/02-imbalance.png) · [Each rare mode](../m3/figures/06-individual-rare-modes.png) · [Individual runs](../m3/tables/runs.csv) · [Paired estimates](../m3/tables/paired-summary.csv)

## RQ2 · What changes with dimension?

At 1% and batch 64, adding independent Gaussian nuisance axes reversed the gated ordering at 128D. Sliced W1 averages empirical one-dimensional Wasserstein distances along 32 unit directions in the full space.

| Dimensions | Gated W | Gated D | TV W / D | Sliced W1 W / D | ms per update W / D |
|---|---:|---:|---:|---:|---:|
| 2 | .504 ± .106 | .305 ± .043 | .024 / .028 | .234 / .129 | 4.34 / .60 |
| 8 | .413 ± .208 | .237 ± .009 | .031 / .023 | .095 / .065 | 4.33 / .61 |
| 32 | .320 ± .120 | .143 ± .120 | .028 / .036 | .079 / .056 | 4.37 / .65 |
| 128 | .185 ± .109 | .347 ± .032 | .030 / .037 | .103 / .135 | 4.62 / .95 |

At 128D, nuisance SD was .151 / .106 versus .35 real. Both lost substantial variability. Mean assigned within-mode plane SD exceeded .70 for both throughout. Directions dilute the informative plane as dimension grows. Lower projected distance across dimensions can therefore coexist with worse recovery. Fixed regularization also changes relative to the cost scale. [Dimension figure](../m3/figures/03-dimensions.png) · [Covariance checks](../m3/tables/nuisance.csv)

## RQ3 · What does the budget buy?

**Synthetic.** FP32 on one Apple M4 CPU thread, 49,794–66,048 parameters. The 54 runs used 1,157 s training and 1,225 s wall, maximum process RSS 401 MiB. At 1%, 2D, batch 64, W-Flow took about 7.2× as long per update. Warmed forward rates at batch 1,024 were 2.20 / 2.28 million draws/s.

- At a **3 s training cap**, the latest 4,096-draw evaluations were steps 500, 500, 500 / 4,500, 4,500, 5,000. Sliced W1 was .327 ± .048 / .211 ± .051 and rejection 45.7% / 24.6%.
- At **288,000 real observations**, batch 32 × 9,000 versus batch 64 × 4,500 gave rejection 36.6% versus 33.7% for W-Flow and 21.8% versus 25.8% for Drifting. At equal updates the smaller batch raised rejection for both. The budget definition matters.
- **Solver sensitivity.** Row marginal L1 exceeded .02 on 13/486 cross and 4/486 self probes across eight W-Flow runs. On their worst flagged checkpoints, doubling iterations from 80 to 160 reduced the largest residual from .0434 to .00417 and raised median two-plan plus projection cost from 3.52 to 6.88 ms. This reuses fixed particles. The effect on trained models is unknown.

[Learning curves](../m3/figures/04-learning.png) · [Budget selections](../m3/tables/budgets.csv) · [Solver probes](../m3/production-review/fixed-probe.csv) · [Full measurements](../m3/measurements.md)

### Visual training and inference

All visual training used MPS FP32. Costs are cumulative to the **training endpoint**, including earlier stages. Training includes sampling, updates and synchronization. Active run wall also includes validation, diagnostics, I/O and bookkeeping, excluding gaps between launches and external preparation. Memory columns give maxima across recorded stages and methods. Process high-water RSS can carry over between jobs. MPS tensor allocation and driver snapshots are sampled values. These numbers overlap and cannot be summed.

| Study · chip | Updates × batch = real draws per method | Parameters | Train s W / D | Wall s W / D | RSS / allocated / driver MiB |
|---|---:|---:|---:|---:|---:|
| M4 MNIST · M6 | 6k × 64 = 384k | 111,705 | 104.7 / 48.6 | 106.9 / 50.1 | 1,171 / 4.8 / 1,085 |
| MNIST V2 · M4 | 100k × 64 = 6.4M | 473,425 | 7,400 / 2,599 | 7,475 / 2,649 | 12,138 / 17.6 / 1,192 |
| KTH V2 · M6 | 100k × 32 = 3.2M | 1,229,873 | 29,756 / 16,895 | 29,965 / 17,033 | 2,592 / 46.0 / 2,228 |

**Common elapsed-time comparison.** Take the latest available measurement per method under the shorter endpoint time, without interpolation. M4 uses logged active time at evaluation. V2 uses the cumulative wall time in retained 5k states before the save, plus complete prior stages. These retrospective caps leave unequal slack. They do not choose the official models.

| Validation measure | Equal endpoint updates W / D | Cap s | Steps at cap W / D | Actual s W / D | Score at cap W / D |
|---|---:|---:|---:|---:|---:|
| M4 digit FD, 500 | 35.56 / 40.26 | 50.05 | 2.5k / 6k | 44.17 / 50.05 | 52.90 / 40.26 |
| V2 digit FD, 500 | 25.12 / 25.68 | 2,649.30 | 30k / 100k | 2,390.10 / 2,649.30 | 26.43 / 25.68 |
| V2 video composite, 96 | .2055 / .2271 | 17,032.58 | 55k / 100k | 16,545.21 / 17,032.58 | .2716 / .2271 |

W-Flow had lower validation scores at equal final updates. Drifting had lower scores under these caps. Checkpoint spacing, a single seed and device-specific timing limit generalization.

**One-step inference.** Measured on the same Apple M4, native MPS FP32, PyTorch 2.12.1, two CPU threads. Five warm-ups then 20 synchronized, alternating passes per method and batch. Latents were already on device. Excludes loading, RNG, transfers, rendering and scoring. Entries show batch-one median [quartiles] in ms and batch-eight throughput from the median batch time.

| Selected pair | W latency | D latency | W / D outputs per second at batch 8 |
|---|---:|---:|---:|
| M4 digits 6k | 1.20 [1.14, 1.71] | 1.16 [1.14, 1.24] | 6,202 / 6,260 |
| V2 digits 95k | 1.45 [1.43, 1.51] | 1.43 [1.41, 1.48] | 4,404 / 4,421 |
| V2 clips 90k | 4.39 [3.55, 5.37] | 4.30 [3.62, 5.80] | 420 / 392 |

Inference uses the same network per pair and one neural evaluation per image or entire clip. The observed spread gives little reason to prefer either method for latency. DDPM was deferred, so the diffusion comparison remains untested. [Checkpoint IDs, hashes and costs](evidence.json) · [Raw timings](inference.json)

## Visual findings and RQ4 · How far does one-step generation extend?

Both V2 studies minimized the **mean validation score of both methods at the same retained update**, breaking ties earlier. They used exponential moving average (EMA) weights. Neither test scores nor galleries entered selection.

### MNIST · balanced 28 × 28 digits

M4 used a convolutional upsampler, original weights, seed 402 and normalized full/pooled pixels ($\varepsilon=.00932$, 40 iterations). V2 used seed 628, a wider residual upsampler, pixels and two supervised feature groups. Adam learning rates were .001 and .0005. Both V2 studies used group-specific W-Flow regularization at .16 times calibrated median training costs and initially 80 iterations.

MNIST used 55k training, 5k validation and 10k test images. The independent two-convolution reader achieved 98.13% real test accuracy, with per-digit recall 96.51–99.29%. FD compares Gaussian means and covariances in its 64-dimensional feature space. This is a reader-specific Fréchet distance. TV uses all predictions against the uniform prior. Each test row uses 10,000 generated draws and a balanced 1,000 real images per digit, with repeats for short classes (9,786 unique).

| Official test pair | FD W / D | TV W / D | Confidence below .8 W / D | Mean confidence W / D |
|---|---:|---:|---:|---:|
| M4 fixed 6k | 19.590 / 24.004 | .0723 / .0531 | 27.27% / 26.65% | .867 / .868 |
| V2 parent 20k | 12.135 / 11.298 | .0678 / .0374 | 23.75% / 21.51% | .884 / .894 |
| **V2 selected 95k** | **8.595 / 7.206** | **.0531 / .0332** | **20.96% / 17.20%** | **.898 / .915** |

- The [95k seal](reports/mnist-official.json) matches the minimum of 17 validation pairs (20k through 100k every 5k). Mean FD was 22.341 versus 25.399 at 100k. The 500-draw validation ordering (22.060 / 22.623) reversed on test. FD depends on sample count. V2 real–real FD was 13.776 on validation and .032 on test, where reference draws overlap heavily.
- All ten predicted classes exceeded half their target in each test report. At 95k, digit 5 accounted for 12.00% / 11.71% of all predictions, or 11.85% / 11.46% among 7,904 / 8,280 accepted. The respective 95% Wilson intervals on all draws were 11.38–12.65% / 11.09–12.35%. These quantify sampling only. Predicted-class feature variance traces were 1.08–1.42 / 1.05–1.24 times real-class values. Excess spread can include artifacts. Real reference rejection was 3.12%.
- Many digits are recognizable, with broken or ambiguous strokes in both grids. The 95k pair improved these metrics over its own 20k parent. **The test set had already been used for M4 and the V2 parent.** This limits independence. M4 to V2 also changed architecture, representation, seed, budget and EMA, preventing attribution to one change.

[M4 reports and reader confusion](../../models/mnist-6000/) · [95k W grid](figures/mnist-95000-wflow.png) · [95k D grid](figures/mnist-95000-drifting.png) · [All V2 reports and per-class results](reports/)

### KTH · six actions

**Official held-out test.** At the selected 90k EMA checkpoint the composite score was .19257 / .17335 and predicted class TV was .1417 / .1208. Flicker affected 9.17% / 8.75% of generated clips and 4.17% of real test clips. These estimates use 240 clips per method. See the [complete test results and temporal controls](kth-test/README.md).

#### Validation and model selection

Seed 503, Adam .0004, 128-D latent, spatial and temporal residual blocks with a resize-convolution head. A supervised encoder provided appearance, fine, shape, motion and global features. Each grayscale clip contains 16 frames of 64 × 64 at 12.5 fps. The split preceded extraction from 599 recordings. Train / validation / test contain 8 / 8 / 9 disjoint people and 2,026 / 1,991 / 2,156 clips. The methods saw identical training clip indices under uniform action sampling.

After a failed W-Flow probe at 3,250, recovery resumed at 3,000. From 3,001 the solver retried out-of-tolerance plans at unchanged regularization. All 2,234 recorded retries passed at 160 iterations (largest accepted marginal L1 .0199982). W-Flow wall time includes the failed attempt.

The independent action CNN scored **79.58% on 480 real validation clips**, 53.96% shuffled and 36.88% repeated. Its ordered per-action recall ranged from 62.5% to 100%. Its standardized embeddings define sliced W1 over 64 directions and the total variance ratio $r$ (generated/real). The composite adds to sliced W1 .25 × predicted TV, .1 × $|\log r|$ and .25 × each absolute static and flicker rate gap from real. The 96-clip rule selected **90k out of 20 pairs**, mean .213735 versus .216284 at 100k. The following larger report uses 240 draws per method against 240 unique validation clips, 40 per action. It reuses validation and cannot independently confirm selection.

| 90k EMA | Composite | Sliced W1 | TV | $r$ | Confidence below .7 | Predicted counts in action order |
|---|---:|---:|---:|---:|---:|---|
| W-Flow | .20485 | .14215 | .1417 | .909 | 18.33% | 51, 29, 30, 63, 36, 31 |
| Drifting | .18408 | .13069 | .1208 | .947 | 21.25% | 39, 33, 43, 66, 32, 27 |

Order is boxing, handclapping, handwaving, jogging, running, walking. Both overpredicted jogging (Wilson 95% intervals 21.1–32.2% / 22.2–33.5% versus 16.7% target). Per-action variance ratios ranged .56–2.69 / .46–2.25. Generated groupings use predictions, real groupings use labels. The reports also preserve a separate hand-crafted nearest-neighbor reader. The table uses the CNN.

| Active image area | Brightness | Mean absolute frame change | Mean absolute second difference | Static | Flicker |
|---|---:|---:|---:|---:|---:|
| Ordered real | .508 | .01409 | .02278 | 5.42% | 10.83% |
| W-Flow | .730 | .01787 | .02565 | 0% | 9.17% |
| Drifting | .732 | .01793 | .02501 | .42% | 8.75% |
| Repeated first real frame | .511 | 0 | 0 | 100% | 0% |
| Shuffled real | .508 | .02807 | .05352 | 0% | 44.58% |

Static and flicker use training percentiles 5 and 95 of the two change measures, excluding padding. Motion exceeds the static control and second differences lie closer to ordered than shuffled real clips. Both methods are markedly too bright. Silhouettes blur, distort or disappear. The minimum nearest-training pixel RMS among four checked draws per method was .0666 / .0700, too few to rule out memorization. All 18 blinded rating rows are blank.

**RQ4 is partially supported.** Consumer hardware produced moving clips in one pass. Production ran on the Apple M6 and inference was verified on the M4. The controls establish sensitivity to motion. Coherent human actions, human recognition rates and generalization across training seeds remain unverified. A previous 240-clip validation check even favored 100k on the pair mean (.186091 / .187303), illustrating sensitivity to sample size. We retained the predefined selection.

[90k W clips](figures/kth-90000-wflow.gif) · [90k D clips](figures/kth-90000-drifting.gif) · [CNN controls and confusion](reports/kth-evaluator.json) · [W report](reports/kth-90000-validation-wflow.json) · [D report](reports/kth-90000-validation-drifting.json)

## RQ5 · Does smaller batch size amplify imbalance?

At 1%, the chance of seeing neither minority mode is $(1-m)^B$. Observed absence rose from 52.37% to 71.97% when halving batch 64 to 32 (theory 52.56% to 72.50%). At 25% both rates were below .01%. At 9,000 updates, the paired changes in gated recovery were −.036 ± .095 / −.019 ± .214 at 1% and −.166 ± .019 / −.125 ± .041 at 25%. The difference of changes was +.131 ± .083 / +.106 ± .181. Visibility fell sharply, yet these two exploratory contrasts show no clear selective penalty for W-Flow. Changing batch size also changes observations per update. [Batch figure](../m3/figures/05-restricted-batches.png) · [Within-seed contrasts](../m3/tables/interaction.csv)
