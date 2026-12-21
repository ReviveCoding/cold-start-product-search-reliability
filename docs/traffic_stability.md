# Traffic stability of catalog ranking

The original [catalog study](catalog_ranking.md) used `catalog-ordinal-v1`
at revision `7c0c5ae1`. Its utility p10 was negative on traffic seeds 307
and 309. With `catalog-margin-v2`, the corresponding values rose from
-1.1 on both seeds to +5.9 and +4.9. This result applies to the fixed
synthetic catalog. Changing the catalog remains a separate research problem.

## How a local promotion changed other queries

Each scenario accumulates clicks per product across queries. One first click
adds 0.04 to 0.06 times ln(2) to later scores, or 0.0277 to 0.0416.
That exceeds the 0.01275 maximum transfer. The original score difference
between ranks 10 and 11 within one fit level was only 0.00571.

For each event, replay the promoted order using the base arm's click
counts immediately before the event. Reuse the same query and position
draws and discard updates from this diagnostic order. Its discovery count
minus the base count measures immediate change. The full promoted count
minus the diagnostic count measures propagation through earlier clicks.

Across the 21 losing pairs on seeds 307 and 309, the immediate change was
+11 relevant cold clicks and propagation contributed -207, for a net
change of -196. Queries with no static promotion accounted for -241 of
the net change. Neither irrelevant exposure nor false warm-up contributed
to the loss. The two simulated arms matched the original daily utilities
on all 3,600 rows. This decomposition is conditional on the losing pairs.

## Model change

The retriever, all 3,292 query-product rows, fitted predictors, transfer
features and release configuration are unchanged. Both arms use the same
new base. The gate still checks semantic match, support, confidence,
compatibility and risk. It can promote at most one item from ranks 11
through 15 per query. No simulation feedback enters the static ranker.

1. On broad category queries, weight the temporally calibrated click
   estimate twice as heavily as the smoothed item CTR. This reduces the
   influence of a few historical impressions. Specific queries retain the
   original pooled and history-conditional ranks.
2. Keep the 0.65 semantic and 0.35 behavioral blend. Within each query
   and fit level, scale its rounded utility to the observed minimum and
   maximum. A constant group receives 1. Unmatched items receive 0.
3. Combine two parts reciprocal rank discount `40 / (39 + rank)` with
   one part scaled utility. Multiply by 0.35 and add the level prior
   0, 0.10, 0.375 or 0.65. Within a level both terms preserve order.
   The discount is monotone across levels. The first gap is at least
   0.10 and each subsequent gap is at least `0.275 - 0.35 / 3`.

For “commuter backpack” the rank 9 to 11 gap widened from 0.01167 to
0.02094. The same candidate entered at rank 10, leaving rank 9 in place.
Across all queries, ten promotions remained. The number entering at rank
9 dropped from eight to one. The other nine entered at rank 10.
Archived v1 snapshots retain the original formula. Unversioned snapshots
retain percentile fusion.

## Fixed regression

The [smoke configuration](../configs/smoke.yaml) uses seed 42. Release
thresholds and the [simulator](../src/product_search/simulation/dynamic.py)
are unchanged. The score blends were selected during development using
static and traffic diagnostics. These are regression results.

| Measurement | v1 | v2 |
|---|---:|---:|
| Final NDCG@10 | 0.919195 | 0.920210 |
| Cold NDCG@10, base | 0.404174 | 0.407170 |
| Cold NDCG@10, final | 0.419737 | 0.423457 |
| Cold change | +0.015563 | +0.016288 |
| Cold change, lower 95% bound | +0.003210 | +0.003883 |
| Warm NDCG@10, final | 0.681417 | 0.678023 |
| Warm change | -0.008070 | -0.009135 |
| Future logged NDCG@10 | 0.954870 | 0.955834 |
| Mean paired utility change | +30.13 | +29.12 |
| Worst scenario mean change | +21.07 | +16.00 |
| Utility change p10 | +0.9 | +4.9 |
| Pairs with a loss | 8/90 | 3/90 |
| Passed release checks | 29/29 | 29/29 |

Warm change remained above the -0.010 limit. The lower confidence bound
was -0.015041 against a -0.020 limit. The four unchanged sensitivity
finalists at 0.0125, 0.01275, 0.013 and 0.01325 returned p10 values of
+4.8, +4.9, +4.9 and +4.8. Direct serving matched batch product order
and gate actions on all 48 query IDs with no fallbacks. The largest
absolute top-ten score difference was below 1e-10.

## Traffic replays

Each seed uses 30 replications of three scenarios, ten days and 120
requests per day. The base and promoted arms share random draws.
Each pair contributes the ten-day sum for one scenario and replication.
The reported p10 is the linear 10th percentile of paired differences.

Seeds 301 through 310 were known during development. Seeds 10001 through
10020 were reserved until the scoring rule was fixed. All runs use the
same underlying catalog, histories, trained models and queries.

| Measurement | 301–310 v1 | 301–310 v2 | 10001–10020 v1 | 10001–10020 v2 |
|---|---:|---:|---:|---:|
| Mean base utility | 1245.78 | 1258.96 | 1243.35 | 1257.87 |
| Mean final utility | 1281.84 | 1289.25 | 1278.59 | 1288.66 |
| Mean paired change | +36.06 | +30.29 | +35.24 | +30.80 |
| Pooled p10 | +2.9 | +3.0 | +1.0 | +3.0 |
| Pooled p05 | -7 | -1 | -6 | 0 |
| Pairs with a loss | 70/900 | 51/900 | 150/1800 | 85/1800 |
| Seeds with negative p10 | 2/10 | 0/10 | 5/20 | 0/20 |

Mean final utility rose in both sets. The new base gained more than the
final policy, reducing the incremental mean contribution of transfer.
Individual losses remain. On seeds 307 and 309, 18 of the 21 previous
losses became nonnegative and five previously nonnegative pairs lost
utility. All 30 v2 replays had zero irrelevant exposure and false
warm-up in both arms.

In ascending seed order the v2 p10 values were

- 301–310  +3.0, +2.0, +1.9, +5.9, +4.6, +2.0, +5.9, +5.9, +4.9, +3.7
- 10001–10010  +2.9, +2.0, +4.0, +4.8, +4.9, +2.0, +3.0, +4.0, +1.0, +4.0
- 10011–10020  +3.8, +1.0, +7.9, +3.8, +3.0, +3.9, +2.9, +3.0, +5.9, +3.9

## Catalog changes

Rescoring the six archived development catalogs with v2 and their
original simulation seeds produced the following diagnostics. Each
catalog changes the products, queries and training data. No catalog in
this table qualifies for a claim of stable transfer.

| Generator and traffic seed | v1 p10 | v2 p10 | v2 cold NDCG change |
|---|---:|---:|---:|
| 101 | +5.9 | -3.3 | +0.00877 |
| 102 | -5.0 | -2.1 | +0.00674 |
| 103 | -17.1 | -10.1 | +0.00358 |
| 104 | -5.1 | -17.3 | -0.00006 |
| 105 | -14.0 | -10.0 | +0.00817 |
| 106 | -9.1 | -7.0 | +0.00870 |

The regressions on 101 and 104 limit the result to traffic variation on
the qualified catalog. A different catalog requires its own qualification.
The archived V5 decision on personalized placement remains closed.

## Reproduction

Run the [local qualification commands](catalog_ranking.md#reproduction)
in separate checkouts of each version. In the extra traffic replay loop,
run `range(301, 311)` and `range(10001, 10021)` separately, clearing the
list of paired differences before each group. For absolute utility, take
the mean of each column of the paired table over the same rows.

On the local CPU, Python 3.11 replayed the Linux ranking output and
Python 3.13 independently replayed the Windows ranking output. All 2,700
v2 utility pairs and 30 scenario summaries matched exactly across runs.
