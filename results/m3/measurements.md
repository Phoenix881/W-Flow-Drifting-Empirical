# Production measurements

Entries of the form mean ± SD use three independently trained generators. Each final run contributed 200,000 draws. Percentages for assigned and gate-accepted mass divide by all generated draws. Signed paired differences use W-Flow minus Drifting.

## RQ1 · Minority probabilities

Recovery 1 matches the target. Absolute error is computed within each run before averaging.

| Target % | Method | Mode 6 % | Mode 7 % | Combined % | Raw recovery | Absolute error (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | W-Flow | 12.268 ± 1.006 | 13.075 ± 0.683 | 25.342 ± 0.607 | 1.014 ± 0.024 | 0.460 ± 0.476 |
| 25 | Drifting | 13.057 ± 0.771 | 13.296 ± 0.662 | 26.354 ± 0.118 | 1.054 ± 0.005 | 1.354 ± 0.118 |
| 5 | W-Flow | 2.713 ± 0.236 | 2.726 ± 0.256 | 5.439 ± 0.473 | 1.088 ± 0.095 | 0.500 ± 0.372 |
| 5 | Drifting | 2.796 ± 0.053 | 2.897 ± 0.131 | 5.693 ± 0.155 | 1.139 ± 0.031 | 0.693 ± 0.155 |
| 1 | W-Flow | 0.779 ± 0.176 | 0.854 ± 0.034 | 1.633 ± 0.142 | 1.633 ± 0.142 | 0.633 ± 0.142 |
| 1 | Drifting | 0.644 ± 0.213 | 0.527 ± 0.176 | 1.171 ± 0.378 | 1.171 ± 0.378 | 0.318 ± 0.187 |
| 0.1 | W-Flow | 0.004 ± 0.003 | 0.012 ± 0.019 | 0.016 ± 0.022 | 0.162 ± 0.219 | 0.084 ± 0.022 |
| 0.1 | Drifting | 0.062 ± 0.054 | 0.077 ± 0.059 | 0.139 ± 0.097 | 1.392 ± 0.973 | 0.088 ± 0.014 |

## RQ1 · Fidelity and coverage

Accepted recovery divides accepted minority mass per all draws by its identically gated real estimate. Conditional recovery divides minority share among accepted draws by that share in the real reference.

| Target % | Method | Accepted minority % | Accepted recovery | Conditional recovery | Rejected % | Observed / 8 | Half-target / 8 | TV | Sliced W1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25.0 | W-Flow | 17.152 ± 0.376 | 0.691 ± 0.014 | 1.035 ± 0.034 | 33.8 ± 1.0 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.032 ± 0.005 | 0.232 ± 0.030 |
| 25.0 | Drifting | 22.745 ± 0.411 | 0.917 ± 0.014 | 1.045 ± 0.016 | 13.1 ± 0.4 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.026 ± 0.004 | 0.122 ± 0.028 |
| 5.0 | W-Flow | 2.417 ± 0.183 | 0.486 ± 0.037 | 0.700 ± 0.071 | 31.1 ± 2.0 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.039 ± 0.015 | 0.260 ± 0.069 |
| 5.0 | Drifting | 3.270 ± 0.281 | 0.658 ± 0.057 | 0.764 ± 0.069 | 14.7 ± 0.3 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.029 ± 0.004 | 0.128 ± 0.018 |
| 1.0 | W-Flow | 0.505 ± 0.101 | 0.504 ± 0.106 | 0.731 ± 0.143 | 31.8 ± 2.6 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.024 ± 0.012 | 0.234 ± 0.048 |
| 1.0 | Drifting | 0.306 ± 0.045 | 0.305 ± 0.043 | 0.354 ± 0.055 | 14.6 ± 1.3 | 8.0 ± 0.0 | 8.0 ± 0.0 | 0.028 ± 0.012 | 0.129 ± 0.028 |
| 0.1 | W-Flow | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 31.2 ± 1.0 | 8.0 ± 0.0 | 6.3 ± 0.6 | 0.031 ± 0.011 | 0.229 ± 0.021 |
| 0.1 | Drifting | 0.011 ± 0.014 | 0.117 ± 0.153 | 0.134 ± 0.173 | 14.1 ± 1.4 | 8.0 ± 0.0 | 7.3 ± 1.2 | 0.028 ± 0.005 | 0.146 ± 0.006 |

## RQ2 · The 1% ring across dimensions

The component axis SD is 0.35. Within-mode spreads include all nearest-center assignments and equally weight populated modes with at least two draws. Correlation uses the off-diagonal entries from 4,096 fixed draws. Other moments use 200,000 draws.

| d | Method | Assigned recovery | Accepted recovery | Plane TV | Full-space sliced W1 | Real–real W1 | Mean within-mode axis SD | Nuisance axis SD | Nuisance correlation RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | W-Flow | 1.633 ± 0.142 | 0.504 ± 0.106 | 0.024 ± 0.012 | 0.234 ± 0.048 | 0.012 ± 0.003 | 0.751 ± 0.100 | — | — |
| 2 | Drifting | 1.171 ± 0.378 | 0.305 ± 0.043 | 0.028 ± 0.012 | 0.129 ± 0.028 | 0.012 ± 0.003 | 0.738 ± 0.024 | — | — |
| 8 | W-Flow | 1.361 ± 0.509 | 0.413 ± 0.208 | 0.031 ± 0.004 | 0.095 ± 0.012 | 0.006 ± 0.003 | 0.737 ± 0.062 | 0.289 ± 0.017 | 0.089 ± 0.031 |
| 8 | Drifting | 0.921 ± 0.234 | 0.237 ± 0.009 | 0.023 ± 0.002 | 0.065 ± 0.005 | 0.006 ± 0.003 | 0.837 ± 0.067 | 0.344 ± 0.003 | 0.048 ± 0.006 |
| 32 | W-Flow | 1.142 ± 0.219 | 0.320 ± 0.120 | 0.028 ± 0.010 | 0.079 ± 0.004 | 0.003 ± 0.001 | 0.733 ± 0.059 | 0.209 ± 0.002 | 0.143 ± 0.004 |
| 32 | Drifting | 0.628 ± 0.479 | 0.143 ± 0.120 | 0.035 ± 0.013 | 0.056 ± 0.008 | 0.003 ± 0.001 | 0.864 ± 0.048 | 0.260 ± 0.007 | 0.112 ± 0.007 |
| 128 | W-Flow | 0.830 ± 0.115 | 0.185 ± 0.109 | 0.030 ± 0.014 | 0.103 ± 0.008 | 0.002 ± 0.000 | 0.752 ± 0.055 | 0.151 ± 0.004 | 0.135 ± 0.008 |
| 128 | Drifting | 1.540 ± 0.105 | 0.347 ± 0.032 | 0.037 ± 0.007 | 0.135 ± 0.006 | 0.002 ± 0.000 | 0.829 ± 0.007 | 0.106 ± 0.005 | 0.164 ± 0.003 |

## RQ3 · Equal observations

B32's final checkpoint and B64's retained midpoint use identical evaluation counts and protocols.

| Target % | Method | B | Update | Real draws | Actual train s | TV | Sliced W1 | Rejected % | Accepted recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25.0 | W-Flow | 32 | 9000 | 288000 | 29.94 ± 0.40 | 0.039 ± 0.015 | 0.267 ± 0.069 | 43.7 ± 1.0 | 0.525 ± 0.007 |
| 25.0 | W-Flow | 64 | 4500 | 288000 | 19.37 ± 0.28 | 0.048 ± 0.003 | 0.297 ± 0.027 | 37.1 ± 1.0 | 0.641 ± 0.028 |
| 25.0 | Drifting | 32 | 9000 | 288000 | 4.06 ± 0.01 | 0.033 ± 0.005 | 0.161 ± 0.030 | 19.8 ± 0.6 | 0.792 ± 0.035 |
| 25.0 | Drifting | 64 | 4500 | 288000 | 2.69 ± 0.02 | 0.022 ± 0.002 | 0.126 ± 0.005 | 17.1 ± 1.4 | 0.818 ± 0.036 |
| 1.0 | W-Flow | 32 | 9000 | 288000 | 30.56 ± 0.50 | 0.040 ± 0.004 | 0.237 ± 0.007 | 36.6 ± 0.6 | 0.469 ± 0.022 |
| 1.0 | W-Flow | 64 | 4500 | 288000 | 19.32 ± 0.23 | 0.042 ± 0.018 | 0.257 ± 0.034 | 33.7 ± 1.5 | 0.508 ± 0.016 |
| 1.0 | Drifting | 32 | 9000 | 288000 | 4.24 ± 0.08 | 0.043 ± 0.011 | 0.183 ± 0.014 | 21.8 ± 1.0 | 0.286 ± 0.182 |
| 1.0 | Drifting | 64 | 4500 | 288000 | 2.75 ± 0.08 | 0.035 ± 0.008 | 0.187 ± 0.025 | 25.8 ± 0.6 | 0.151 ± 0.158 |

## RQ3 · Shared training seconds

Shown for 2D, B64 and 1%. Each run uses its latest 4,096-draw evaluation within the cap. Ranges are across the three seeds. Individual records for every supported pair are in budgets.csv.

| Cap (s) | Method | Selected updates (range) | Selected seconds (range) | TV | Sliced W1 | Rejected % |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | W-Flow | 100–100 | 0.417–0.455 | 0.098 ± 0.009 | 0.680 ± 0.056 | 75.2 ± 1.3 |
| 1 | Drifting | 1500–1500 | 0.895–0.951 | 0.052 ± 0.026 | 0.236 ± 0.031 | 30.9 ± 1.2 |
| 2 | W-Flow | 100–100 | 0.417–0.455 | 0.098 ± 0.009 | 0.680 ± 0.056 | 75.2 ± 1.3 |
| 2 | Drifting | 3000–3000 | 1.792–1.875 | 0.043 ± 0.006 | 0.231 ± 0.015 | 30.1 ± 0.7 |
| 3 | W-Flow | 500–500 | 2.077–2.210 | 0.050 ± 0.019 | 0.327 ± 0.048 | 45.7 ± 2.0 |
| 3 | Drifting | 4500–5000 | 2.743–2.966 | 0.048 ± 0.006 | 0.211 ± 0.051 | 24.6 ± 1.7 |

## RQ3 and selected RQ5 · Equal updates

All rows use 9,000 updates and the same final 200,000-draw protocol. Forward-only throughput measures one neural evaluation per sample in chunks of 1,024.

| Target % | Method | B | Real draws | Accepted recovery | Rejected % | TV | Step ms | Forward draws/s (millions) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25.0 | W-Flow | 32 | 288000 | 0.525 ± 0.007 | 43.7 ± 1.0 | 0.039 ± 0.015 | 3.33 ± 0.04 | 2.22 ± 0.00 |
| 25.0 | W-Flow | 64 | 576000 | 0.691 ± 0.014 | 33.8 ± 1.0 | 0.032 ± 0.005 | 4.30 ± 0.01 | 2.32 ± 0.06 |
| 25.0 | Drifting | 32 | 288000 | 0.792 ± 0.035 | 19.8 ± 0.6 | 0.033 ± 0.005 | 0.45 ± 0.00 | 2.29 ± 0.07 |
| 25.0 | Drifting | 64 | 576000 | 0.917 ± 0.014 | 13.1 ± 0.4 | 0.026 ± 0.004 | 0.60 ± 0.00 | 2.31 ± 0.06 |
| 1.0 | W-Flow | 32 | 288000 | 0.469 ± 0.022 | 36.6 ± 0.6 | 0.040 ± 0.004 | 3.40 ± 0.06 | 2.03 ± 0.07 |
| 1.0 | W-Flow | 64 | 576000 | 0.504 ± 0.106 | 31.8 ± 2.6 | 0.024 ± 0.012 | 4.34 ± 0.04 | 2.20 ± 0.04 |
| 1.0 | Drifting | 32 | 288000 | 0.286 ± 0.182 | 21.8 ± 1.0 | 0.043 ± 0.011 | 0.47 ± 0.01 | 2.18 ± 0.12 |
| 1.0 | Drifting | 64 | 576000 | 0.305 ± 0.043 | 14.6 ± 1.3 | 0.028 ± 0.012 | 0.60 ± 0.01 | 2.28 ± 0.06 |

## Selected RQ5 · Real minibatch visibility

Paired methods saw identical real batches. Each seed contributes once. Theoretical missing probabilities are (1 − m/2)^B and (1 − m)^B.

| Target % | B | Mode 6 absent % | Mode 7 absent % | Theory individual % | Both absent % | Theory both % |
| --- | --- | --- | --- | --- | --- | --- |
| 25.0 | 32 | 1.44 ± 0.15 | 1.42 ± 0.14 | 1.39 | 0.004 ± 0.006 | 0.010 |
| 25.0 | 64 | 0.04 ± 0.03 | 0.01 ± 0.01 | 0.02 | 0.000 ± 0.000 | 0.000 |
| 1.0 | 32 | 85.15 ± 0.07 | 84.52 ± 0.55 | 85.18 | 71.970 ± 0.421 | 72.498 |
| 1.0 | 64 | 72.85 ± 0.22 | 71.83 ± 0.77 | 72.56 | 52.370 ± 0.553 | 52.560 |

## Selected RQ5 · Batch-size contrasts

Differences are computed within each seed and method before taking means and SD. The contrast describes the two selected priors.

| Method | Metric | B32 − B64 at 25% | B32 − B64 at 1% | 1% change minus 25% change |
| --- | --- | --- | --- | --- |
| W-Flow | gate_recovery | -0.166 ± 0.019 | -0.036 ± 0.095 | 0.131 ± 0.083 |
| W-Flow | rejection | 0.099 ± 0.003 | 0.048 ± 0.024 | -0.051 ± 0.026 |
| W-Flow | tv | 0.007 ± 0.012 | 0.016 ± 0.015 | 0.008 ± 0.014 |
| Drifting | gate_recovery | -0.125 ± 0.041 | -0.019 ± 0.214 | 0.106 ± 0.181 |
| Drifting | rejection | 0.067 ± 0.010 | 0.072 ± 0.009 | 0.005 ± 0.013 |
| Drifting | tv | 0.007 ± 0.005 | 0.015 ± 0.024 | 0.009 ± 0.028 |

[Per-run evidence](tables/runs.csv) · [Per-mode sampling intervals](tables/modes.csv) · [Paired seed differences](tables/paired.csv) · [Checkpoint selections](tables/budgets.csv)
