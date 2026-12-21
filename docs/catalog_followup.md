# Catalog ranking and independent evaluation

The revised ranking recovered NDCG on 706 and 710. The original observations
on 106, 807 and 808 still miss their respective checks. The additional logs
below do not replace any original observation or release decision.

## Ranking

The comparison uses the [previous candidate](catalog_exposure.md) at
`56539644`. Each cell contains mean NDCG@10 on one synthetic catalog.
The last two columns use the union of retrieved items for each query,
with absent items scored below all retrieved ones.

| Catalog | v3 | Previous candidate | Revised | v3 on union | Revised on union |
|---|---:|---:|---:|---:|---:|
| 702 | 0.897982 | 0.881555 | 0.909333 | 0.880735 | 0.909333 |
| 706 | 0.899562 | 0.893978 | 0.905745 | 0.894131 | 0.905745 |
| 710 | 0.885874 | 0.884507 | 0.886543 | 0.885874 | 0.886543 |

On 706 the query Aster D153 had no resolved product. The first category
peer made commuter bags the anchor, crowding out hiking bags. For unresolved
queries without an explicit category, the retriever can now choose an
attribute within the historically supported category. It requires a unique
leader with a smoothed top-two impression rate above one half, at least
two products, two earlier blocks and one click. Exact matches retain priority.
The same change resolved the decline on 702.

On 710 a running shoes query lost an exact match when exposure balancing
displaced product 154 at rank ten. The item had clicks in four earlier
blocks out of five first-position appearances. Before allocating any
transfer, a warm boundary item with first-position clicks in at least
two blocks and a strict majority of first impressions can exchange scores
with the nearest warm prefix peer in the same matched tier with no such
clicks. Tied scores are exempt. Historical position carries information
about the synthetic logger's relevance and quality ordering. It is a
potential source of bias on other loggers.

The Q-RSBT relation estimates, evidence requirements, budget, maximum
boost of 0.01275 and single entry from ranks 11 to 15 remain in force.
No ranking rule uses a seed, current click, current position or judgment.
Across 42 existing catalogs, 17 improved and 25 tied in final NDCG@10.
The mean change was +0.004098. The [model ledger](followup_models.csv)
reports conventional and common-pool results where a v3 snapshot exists.

## Utility and tradeoffs

The [run ledger](followup_runs.csv) uses the original ten-day simulator,
120 requests per day, three scenarios and 30 replications. Each p10 is
the tenth percentile of 90 paired differences in total utility. Shared
catalogs and traffic make runs dependent. A positive p10 can include losses.

| Panel | Runs | Minimum p10 | Negative pairs | Mean gated utility |
|---|---:|---:|---:|---:|
| All previous runs | 164 | 1.0 | 21 / 14,760 | 1,365.49 |
| Original traffic subset | 30 | 13.9 | 0 / 2,700 | 1,301.55 |
| Original changed catalogs subset | 78 | 7.9 | 4 / 7,020 | 1,378.16 |
| Traffic 30001 through 30010 on 42 | 10 | 12.9 | 0 / 900 | 1,302.27 |
| Catalogs 921 through 930 | 30 | 3.0 | 1 / 2,700 | 1,314.34 |

Neither irrelevant exposure nor false warm-up increased against the
corresponding base in any run. Mean gated utility on the previous 164
runs rose from 1,357.76. Individual losses rose from 20 to 21. The worst
pair fell from −11 to −12 on the full panel. On 913, traffic 5401, the
new minimum was −12 even though mean utility rose by 38.62. Catalog means
declined on 705, 710, 905 and 906 by 0.03, 0.77, 0.18 and 1.44 units.

## Future click probabilities

On 106 the frozen forecast scored 0.154723 against the 0.15 Brier limit.
There were 197 clicks in 859 eligible observations. In the low-probability
group, 56 clicks occurred against 33.22 expected. The generating probabilities
themselves scored 0.152735. This is an observed score, not a lower bound.
Four alternative pre-display forecasts using earlier history also exceeded
0.15 here and raised mean Brier across the 42 catalogs. We kept the original
forecast. No information from the current display enters the model.

The [future-block ledger](followup_future.csv) retains the original row
for each catalog. It fixes the historical interactions, catalog cutoff,
retriever and fitted models. Only the final block gets new random draws.
The diagnostic checks that it can reproduce the original events and
predictions before reporting any replications.

| Catalog | Original Brier | Additional blocks | Mean Brier | Above 0.15 |
|---|---:|---:|---:|---:|
| 106 | 0.154723 | 20 | 0.138141 | 2 |
| 710 | 0.144197 | 20 | 0.149305 | 10 |
| 42 | 0.135142 | 5 | 0.130320 | 0 |
| 706 | 0.133452 | 5 | 0.135249 | 0 |
| 807 | 0.143779 | 5 | 0.132522 | 0 |
| 808 | 0.139066 | 5 | 0.142064 | 0 |

The initial five blocks on 710 had four misses. The subsequent 15 had
six. In a separate simulation using the generating probabilities for
diagnosis only, the mean Brier across 256 new blocks was 0.133831 on
106 and 0.143351 on 710. That simulation initialized each last block with
a child stream from `numpy.random.SeedSequence(20261221).spawn(256)`
and accumulated squared error on the same frozen catalog. Only one
block on 106 reached its original generator score. The first result is consistent with unusual sampling
variation. The second catalog has less margin against the fixed limit.

## Independent policy evaluation

The known-propensity laboratory draws its own policies, contexts and
rewards. Ranking changes cannot change its importance weights. On 807
the coefficient of variation of the weights was 0.9265. The effective
sample size was 2,690.50, below 3,000. On 808 the doubly robust estimate
had absolute error 0.016600, within 0.02, but the upper confidence limit
0.641432 fell 0.000268 short of the known value 0.641700.

Changing the initial row count also changes the policy draws in this
laboratory. The optional extension keeps the policy and reward parameters fixed
and appends independent contexts, actions and rewards. We checked
every original row and probability array against the extended prefix.
The empirical target is recomputed on the entire context sample. The same five checks apply.
The extended 807 ESS was 5,444.24. On 808 the interval [0.623967, 0.644969]
included the extended target 0.641035.

| Policy seeds | Original 5,000 | Extended 10,000 |
|---|---:|---:|
| Original 42 | 40 / 42 | 42 / 42 |
| 921 through 930 | 9 / 10 | 9 / 10 |
| Separate policy-only panel 1001 through 1030 | 24 / 30 | 29 / 30 |

The [policy ledger](followup_ope.csv) shows both samples for every seed.
The original interval missed on 928. Extended intervals missed on 924
and 1029. No run selects the better interval retrospectively. The release
path uses the original sample and the same bootstrap procedure.

## Local CPU verification

The fixed smoke run on Python 3.11 passed all 29 checks at 118.4 ms p95.
The initial concurrent run recorded 243.4 ms and failed the 150 ms gate.
We replaced repeated table operations at the ranking boundary with an
ordered array pass. The final benchmark also ran under less CPU contention,
so the two runs cannot isolate a timing effect. Python 3.13 also passed all 29 checks
with a p95 of 95.7 ms.

All 173 tests passed on both Python versions. All 35 modules passed in
isolated processes with 77% coverage. The independent smoke replay matched
16 files byte for byte. The wheel and source distribution were reproducible.
Fresh fits of 106, 706, 710, 807, 808, 921, 924, 928 and 930 reproduced
both ranked results and metrics byte for byte. Reapplying the final gate
to 165,313 ranked candidates and 89,595 logged test and future rows
reproduced all scores, ranks and transfer decisions in the experiment.

We ran all 29 checks on the smoke configuration for 42. Each other catalog
has 20 ranking, prediction and dynamic checks plus five independent policy
checks. Serving and policy sensitivity were tested on 42 only. No thresholds,
release logic, feedback simulator settings or V5 conclusions changed.

Follow the [catalog reproduction procedure](catalog_exposure.md#reproduction)
with each catalog and traffic pair in the new ledgers. For the separate
diagnostics, supply the same local configuration and fitted artifacts.

```sh
python scripts/replay_future_blocks.py --config "$CONFIG" --future-seeds $(seq 6101 6120)
python scripts/run_ope_validation.py --seed 807 --rows 5000 --additional-rows 5000
```

Use 6101 through 6120 on 106 and 710, and 6101 through 6105 on the other
four catalogs. Substitute each policy seed for 807 to reproduce both samples.
The additional policy report goes to standard output only.
