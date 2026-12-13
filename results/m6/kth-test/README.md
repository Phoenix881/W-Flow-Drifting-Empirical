# KTH V2 · official test addendum · 13 December 2026

We verified the [seal](official.json), both EMA sources, archive contents, controls and report splits against the recorded 90k selection from the 100k budget. The selection and historical validation evidence remain unchanged.

One paired training seed (503), 240 generated clips per method and 240 unique real references, 40 per action from the subject-disjoint official test partition. The 240-draw validation and test reports reuse the same latent draws. Only the real references change. Equal generated-label counts across reports therefore do not provide an independent replication.

| Split and method | Learned sliced W1 ↓ | Predicted TV ↓ | Variance ratio | Composite ↓ | Confidence below .70 |
|---|---:|---:|---:|---:|---:|
| Validation · W-Flow | .14215 | .1417 | .909 | .20485 | 18.33% |
| Validation · Drifting | .13069 | .1208 | .947 | .18408 | 21.25% |
| [Test · W-Flow](wflow-report.json) | .13232 | .1417 | .951 | .19257 | 18.33% |
| [Test · Drifting](drifting-report.json) | .12450 | .1208 | .991 | .17335 | 21.25% |

| Test comparison | Brightness | Mean absolute frame change | Mean absolute second difference | Static | Flicker |
|---|---:|---:|---:|---:|---:|
| Ordered real | .508 | .01291 | .02051 | 2.92% | 4.17% |
| W-Flow | .730 | .01787 | .02565 | 0% | 9.17% |
| Drifting | .732 | .01793 | .02501 | .42% | 8.75% |
| Repeated real | .510 | 0 | 0 | 100% | 0% |
| Shuffled real | .508 | .02570 | .04861 | 0% | 36.67% |

**RQ4 remains partially supported.** Both models produce motion. Their second differences are closer to ordered than shuffled real clips, yet both are too bright and exceed twice the real flicker rate. Drifting had lower distributional distances in this pair. W-Flow had fewer low-confidence predictions (44 versus 51). The independent CNN achieved 79.58% accuracy on real **validation** clips. Generated samples have no ground-truth action. The rating sheet is blank, and recognizable or temporally coherent human actions remain unverified.

[Results overview](../README.md) · [W-Flow samples](../figures/kth-90000-wflow.gif) · [Drifting samples](../figures/kth-90000-drifting.gif)
