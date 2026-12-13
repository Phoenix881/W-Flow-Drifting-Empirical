# Seed 201 pilot review

All ten approved jobs completed on one CPU thread in FP32. Each final evaluation used 200,000 generated draws, a matched reference and a second real control. The four midpoint rescoring files in this directory use the same count, independent evaluation streams and gate.

| Target | Method | Rejected at 4,500 → 9,000 | Sliced W1 at 4,500 → 9,000 |
| --- | --- | ---: | ---: |
| 25% | W-Flow | 36.50% → 34.57% | 0.233 → 0.274 |
| 25% | Drifting | 17.79% → 13.32% | 0.102 → 0.119 |
| 1% | W-Flow | 32.63% → 31.62% | 0.235 → 0.245 |
| 1% | Drifting | 23.16% → 13.16% | 0.149 → 0.090 |

**The common-budget rule selects 9,000 updates.** The 1% Drifting trajectory qualified, with a 10.01-point rejection improvement and a fall in sliced W1. The real reference rejected 1.04%. No cell deteriorated by the five-point rejection veto. Sliced W1 rose in the other three trajectories. The balanced pair qualified for the separately tagged 20,000-update convergence check. It repeats the same seed's trajectory from initialization and supplies one training replication per method across these budgets.

All recorded W-Flow fixed-probe row errors stayed below 0.02 at L80. The largest was 0.01834 (32D cross). The retained-weight two-solve comparison gave maximum row L1 of 0.01105 at L80 and 0.00143 at L160. The retained checkpoints are a different subset from the regularly logged probes. Keep the raw half-squared cost, ε=1, η=1 and L80. The 1% 128D generators strongly compressed the nuisance coordinates, with average coordinate SD 0.104 for W-Flow and 0.064 for Drifting against 0.350 real. This is a fidelity outcome under the agreed representation.

At 0.1%, W-Flow assigned 0.4065% of all draws to the two minority modes, yet just 0.0310% of all draws were accepted minority samples. Drifting gave 0.0360% assigned and 0.0060% accepted. The two runs saw identical real minibatch sequences and neither minority mode appeared in 94.0% of batches. The subset of points passing the gate changes the interpretation substantially.

The ten manifests total 170.65 seconds of active run wall time. The slowest measured per-method training costs were 4.69 ms/update and 0.955 ms/update. Using those costs for 243,000 updates per method plus 3 seconds per job for evaluation and I/O yields 25.6 minutes, or 32 minutes with 25% headroom. This forecast covers all 54 production cells at 9,000 updates. Reference controls, mode-specific intervals, within-mode spreads, memory, costs and cross/self residuals are available per run in the pilot tables.

[Matched high-count evaluations](matched-evaluations.csv) · [Fixed-particle numerical comparison](fixed-probe.csv) · [Run measurements](../pilot-tables/runs.csv) · [Per-mode evidence](../pilot-tables/modes.csv) · [Nuisance-coordinate checks](../pilot-tables/nuisance.csv)

At 20,000 balanced updates, W-Flow rejection reached 29.38% and sliced W1 reached 0.191. Drifting reached 9.94% and 0.0768. The real rejection remained 1.04%. Both trajectories improved in absolute fidelity over 9,000, with clear residual error. This convergence check leaves the predeclared common selection at 9,000. No numerical threshold was exceeded during the extension. The input SHA-256, all 54 resolved configurations, their IDs and the absolute four-hour deadline were written before the first production launch. [Extension evaluations](../convergence-review/matched-evaluations.csv) · [Production freeze](../production-freeze.json)
