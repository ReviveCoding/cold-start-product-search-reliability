# Catalog ranking and local validation

## Scope

This study compares the catalog ranker with revision `b05be793`. The
[original Windows qualification](windows_local_qualification.md) and
[V5 closeout](v5_selective_promotion_closeout.md) remain historical evidence.
V5 personalized placement remains closed. No online deployment or live
traffic experiment is implied by the offline decision.

The fixed smoke configuration, temporal split, labels, seed 42, 29 release
checks and Q-RSBT rules are unchanged. Smoke results informed model
development, so these numbers measure regression performance. The 95%
intervals quantify paired query resampling on this fixture. They do not
account for model selection or repeated query text.

## Failure mechanism and model

The previous gate moved four items across the boundary. Its cold NDCG
gain was 0.000308. Even choosing the best eligible entry per query under
those fixed scores could only yield about 0.000363. Feedback from early
clicks also changed later exposures. Thirty-two of 90 paired utility
changes were negative. The selected sensitivity row repeated the two
failed measurements.

1. Preserve the entire BM25 and dense union, its scores and its first
   retrieval anchor. Append up to one additional candidate budget using
   explicit category tokens or a uniquely resolved brand and model.
   Resolve identifiers after filtering by launch block. Join judgments
   only after retrieval. Infer candidate intent and category from the
   same text and anchor used by the search service.
2. Separate brand and model agreements, full attribute matches, related
   products and other products. Compare the LambdaMART margin and product
   quality by percentile within each fit level. For broad categories use
   the mean calibrated click probability and smoothed historical CTR.
   For specific requests average each signal's percentile over both the
   fit level and its history cohort. A missing click history changes the
   comparison group without prescribing a delivery position.
3. Use the configured 0.65 and 0.35 weights to order peers. For ordinal
   rank r starting at one, add `0.35 * 40 / (39 + r)` to the level prior
   of 0, 0.34, 0.55 or 0.65. These are model design parameters. The
   discount gives early ranks more separation. The score scale affects
   which gaps the fixed transfer can bridge, so movement is reported below.
   Both arms start from precisely the same scores.
4. Keep Q-RSBT's learned substitute model, confidence, support,
   compatibility and risk checks, ranks 11 through 15, one promotion per
   query and maximum boost 0.01275. Eight entries came from rank 11 and two
   from rank 12 across five unique query strings. Unversioned snapshots
   retain their original percentile fusion when replayed.

## Fixed regression

| Measurement | Previous | Catalog ranker |
|---|---:|---:|
| Query and product pairs | 2,886 | 3,292 |
| Retrieved grade 2 or 3 pairs out of 1,088 available | 997 | 1,081 |
| Overall NDCG@10, candidate pool | 0.917007 | 0.919195 |
| Cold NDCG@10, base | 0.420239 | 0.404174 |
| Cold NDCG@10, after transfer | 0.420548 | 0.419737 |
| Cold change within run | +0.000308 | +0.015563 |
| Warm change within run | -0.000336 | -0.008070 |
| Paired utility p10 | -10.2 | +0.9 |
| Negative utility changes out of 90 | 32 | 8 |
| Selected sensitivity row | FAIL | PASS |
| Passed checks | 26/29 | 29/29 |

The new paired cold interval was [0.003210, 0.027236]. The warm interval
was [-0.014039, -0.003287]. Overall NDCG changed by zero within the new
run. The worst scenario mean utility change was +21.0667. Dynamic irrelevant
exposure and false warm-up were zero in both arms. The four sensitivity
finalists at 0.0125, 0.01275, 0.013 and 0.01325 gave p10 values of
+0.8, +0.9, +0.9 and +0.9.

Expanding recall changes the ideal list used by the original metrics.
As a separate diagnostic, use the same full launch-eligible catalog for
both ideal lists. Preserve top-ten positions and set gains outside the
cohort to zero. This comparison uses the full set of judgments and never
enters the release decision.

| Final NDCG@10 on the common catalog | Previous | Catalog ranker |
|---|---:|---:|
| Overall | 0.905249 | 0.918598 |
| Cold | 0.391124 | 0.416784 |
| Warm | 0.681229 | 0.677734 |

All 48 query IDs returned the same top-ten products and scores in batch
and direct serving, with score tolerance 1e-10 and no fallback. The original
check of 16 deterministic artifacts passed after refitting. Checkout rules
restore the line endings recorded in the frozen V5 manifest. Its verifier
checked all 486 listed artifacts without changing any archived blob.

## Additional traffic and catalog stress tests

After freezing the ranker, we kept the same catalog and changed only
the simulator seed from 301 through 310 inclusive. Each run used three
scenarios, 30 paired replications, ten days and 120 requests per day.
The original regression and this additional check are reported separately.

| Paired utility change | Previous | Catalog ranker |
|---|---:|---:|
| Mean across 900 pairs | +4.8582 | +36.0578 |
| Pooled p10 | -10.0 | +2.9 |
| Pairs with a loss | 312 | 70 |
| Runs with negative p10 | 10/10 | 2/10 |

In ascending seed order, the new p10 values were 2.7, 7.7, 4.9, 2.0,
4.8, 4.9, -1.1, 3.0, -1.1 and 4.0. The worst scenario mean was positive
in every replay. Pooled p10 is the percentile of 900 individual changes.
It differs from the average of the ten percentiles. The runs share the
same underlying queries, catalog and trained models.

Changing the data generator seed also changes the product catalog, queries,
training history and fitted models. The six development catalogs showed
substantial variation. Their diagnostics are listed below to bound the claim.
These are model and simulation runs only. The 29-check decision belongs to
the original smoke configuration.

| Development seed | Cold change | Warm change | Utility p10 |
|---|---:|---:|---:|
| 101 | +0.00949 | -0.00519 | +5.9 |
| 102 | +0.00857 | -0.00659 | -5.0 |
| 103 | +0.00375 | -0.00287 | -17.1 |
| 104 | +0.00560 | -0.00457 | -5.1 |
| 105 | +0.00817 | -0.00665 | -14.0 |
| 106 | +0.00463 | -0.00525 | -9.1 |

A new catalog still needs its own qualification. The results support local
reproduction and an offline comparison within the original catalog.
They do not establish a universal gain for new catalogs.

## Reproduction

Install the project with the pinned development constraints. Run the
standard checks from the repository root in a fresh checkout.

```sh
python scripts/verify_v5_closeout.py
python scripts/run_tests.py
python scripts/integration_validation.py --config configs/smoke.yaml
python scripts/reproducibility_check.py --config configs/smoke.yaml
python scripts/verify_build_reproducibility.py
```

For slower local disks, run the full pipeline first and pass
`--skip-pipeline` to the integration validator on that same output.
For the extra traffic check, use the original simulator on each version's
own ranked file. This does not modify any release artifact.

```python
import numpy as np
import pandas as pd
from product_search.simulation.dynamic import run_dynamic_simulation

ranked = pd.read_csv("artifacts/smoke/ranked_test.csv")
deltas = []
for seed in range(301, 311):
    run = run_dynamic_simulation(
        ranked, seed=seed, days=10, traffic_per_day=120, replications=30
    )
    paired = run.daily.groupby(["replication", "scenario", "policy"]).utility.sum().unstack()
    diff = paired.qrsbt_gate - paired.base
    deltas.extend(diff.tolist())
    print(seed, diff.quantile(0.10))
print(len(deltas), np.mean(deltas), np.quantile(deltas, 0.10), sum(x < 0 for x in deltas))
```
