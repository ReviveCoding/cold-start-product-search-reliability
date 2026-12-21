# Catalog transfer and marginal exposure

[Per-run measurements](catalog_transfer.csv) compare `catalog-margin-v2`
at `7a4f9778` with `catalog-frontier-v3`. Only the configured synthetic
smoke run on catalog 42 received a full release decision. It passed all
29 checks on a local CPU. The simulator, release rules, retrieval pool,
transfer predictors and [V5 decision](v5_selective_promotion_closeout.md)
are unchanged.

## Why six catalogs lost utility

A first click raises the product's later score by 0.0277 to 0.0416.
This exceeds the entire transfer allowance of 0.01275. The simulator
shares product history across queries. A small change near the cutoff
can alter which products earn later clicks, even on other searches.

The [click-history decomposition](traffic_stability.md#how-a-local-promotion-changed-other-queries)
reuses each base event's incoming click counts and position draws for
a third, read-only ranking. On the 111 losing v2 pairs, immediate
changes contributed +78 utility units and subsequent feedback contributed
−1,198. Of the net −1,120, queries with no static promotion accounted for
−421. These sums condition on losses. They do not estimate the average
effect across all pairs.

| Catalog and traffic | Largest loss by query | v2 p10 | v3 p10 | Losing pairs, v2 to v3 | v3 promotions | v3 cold NDCG change |
|---|---|---:|---:|---:|---:|---:|
| 101 | skincare | −3.3 | 0 | 14 to 1 | 7 | +0.008677 |
| 102 | cookware | −2.1 | 0 | 11 to 0 | 5 | +0.006627 |
| 103 | coffee | −10.1 | 0 | 18 to 0 | 4 | +0.005545 |
| 104 | backpack | −17.3 | 0 | 30 to 0 | 4 | +0.005465 |
| 105 | running shoes | −10.0 | +1 | 21 to 1 | 7 | +0.009082 |
| 106 | running shoes | −7.0 | +3 | 17 to 0 | 7 | +0.008502 |

Blocking cold-for-cold exchanges alone left four negative p10 values.
On catalog 104 it removed all six promotions. All nine eligible challengers
for warm slots exceeded the original margin budget. On 102 the exchanges
already displaced warm products, so that restriction alone changed nothing.

## Ranking and eligibility

The [ranker](../src/product_search/ranking/catalog.py) keeps the v2 order
and the 0.65 semantic and 0.35 behavioral mixture. In single-entry mode,
both arms use the same revised score scale. For depth k, the prefix uses
`1 − (rank − 1) / (2k)` and the incumbent uses 0.375. Peers in the next
five positions compete within the same catalog fit level.

Let d be the native deficit from the incumbent and a the positive part
of the calibrated click probability advantage. The adjusted gap at i is
half its deficit plus the smallest residual `max(0, d/2 − 0.35a/3)`
among peers at or below i in that window. This suffix minimum preserves
order and leaves at least half the native deficit. Peers within 0.015
receive the incumbent score minus that gap. Other lower candidates retain
a tenth of their native score. Historical v1 and v2 snapshots replay
their original rules.

The [gate](../src/product_search/policy/gate.py) checks support, semantic
match, confidence, compatibility and risk as before. It protects an existing
cold slot, requires matched fit of at least two, and removes unreachable
proposals before spending the single promotion. A successful promotion
enters at position ten. Subsequent clicks can still change positions.

## Controlling the warm tradeoff

With only the local rule, eight of ten development catalogs 701–710
exceeded the 0.010 warm NDCG loss limit. Seven had passed it under v2.
The [catalog budget](../src/product_search/policy/budget.py) prices each
proposed exchange on historical queries using its position discount and
fit-level gain divided by the historical warm ideal DCG. The estimate
uses the retrieved warm items with judgments on earlier train and
validation impressions. Repeated exposures to the same pair count once.
Historical judgments share the static relevance table with evaluation,
so this is a temporal split and known pairs can recur. Candidate labels
are stripped before computing proposals. Future interactions, evaluation
metrics and seed numbers never enter the policy.

The model groups compatibility to the nearest thousandth, then uses the
confidence-weighted lower estimate of transfer value within each group.
It retains the highest priorities that fit an estimated mean displacement
of 0.0095, with indivisible ties. One scalar threshold travels with the
fitted transfer model into serving and sensitivity checks. A new fit
clears the prior threshold. The budget is approximate. Queries without
an observed positive warm ideal provide no calibration evidence. All ten
development catalogs passed the measured warm limit after calibration.

## Paired results and limits

Each replay has 30 replications and three scenarios. Sum utility over ten
days per arm, then subtract base from gated within each pair. The p10
threshold remains zero. Each row below reports the number of runs with
negative p10, the number of individual losses, and the mean paired delta.
The two extra traffic seeds are shared across changed catalogs.

| Group | Runs | Negative p10, v2 to v3 | Losses, v2 to v3 | Mean delta, v2 to v3 |
|---|---:|---:|---:|---:|
| Smoke 42 | 1 | 0 to 0 | 3 to 0 | 29.12 to 28.58 |
| Traffic 301–310 and 10001–10020 on 42 | 30 | 0 to 0 | 136 to 0 | 30.63 to 31.04 |
| Original failures 101–106 | 6 | 6 to 0 | 111 to 2 | 12.56 to 11.52 |
| Development 701–710 | 10 | 8 to 0 | 188 to 7 | 17.27 to 14.15 |
| Held-out 801–810 | 10 | 8 to 0 | 176 to 4 | 7.90 to 16.29 |
| Traffic 3301 and 3302 on all 26 | 52 | 45 to 0 | 1,015 to 31 | 11.83 to 14.21 |

Catalog 42 retained final NDCG@10 of 0.920210, cold lift of 0.016288
and warm change of −0.009135. Smoke p10 rose from 4.9 to 11.8.
Minimum p10 across the 30 traffic regressions rose from 1.0 to 8.9.
The baseline scale changed, so absolute utility matters too. Mean gated
utility fell from 1,288.86 to 1,285.79 on those 30 runs and from 1,290.60
to 1,287.87 on smoke. On the 78 changed-catalog runs it rose from 1,262.65
to 1,271.40. There were 41 positive and 37 zero p10 values and 44 losses
among 7,020 pairs. The worst individual change was −8.

Catalogs 101–106, exploratory catalogs 111–118 and 701–710 informed
development. The table includes the six original failures, the ten
budget-development catalogs and the ten new catalogs fixed after model
selection. On 801–810 across all three traffic settings, losses fell from
556 to 18 out of 2,700. Of the 30 p10 values, 19 were positive and 11
were zero. Reusing traffic and queries creates dependence between runs.

Separate diagnostics still constrain deployment. Future Brier score
exceeded 0.15 on 106, 701 and 704. Catalog 702 missed the overall NDCG
confidence bound. Catalog 801 missed the cold lift target and 807 missed
future calibration error. Irrelevant exposure increased on 805 in all
three runs. False warm-up increased on 805 in all three runs, on 806
with its own traffic, and on 707 and 808 with traffic 3302. Each new
catalog needs its own full qualification before serving.

## Reproduction

Run the [standard local checks](catalog_ranking.md#reproduction) for
the fixed configuration. For each other catalog, change only `seed` and
`output_dir` in a copy of `configs/smoke.yaml`, then run
`python scripts/run_model_stage.py --config <copy>`. Use a separate output
directory per seed. The generator changes products, queries, interaction
history and fitted models together. The following replay uses the v3 file
and the retained v2 scoring path on the same native predictions.

```python
from pathlib import Path
import pandas as pd
import yaml
from product_search.evaluation.sensitivity import gate_config_from_raw
from product_search.policy.gate import apply_coverage_overreach_gate
from product_search.ranking.catalog import MARGIN_RANKER
from product_search.simulation.dynamic import run_dynamic_simulation

cfg = gate_config_from_raw(yaml.safe_load(Path("configs/smoke.yaml").read_text()))

def replay(path, catalog):
    v3 = pd.read_csv(path)
    v2 = apply_coverage_overreach_gate(v3.assign(base_ranker=MARGIN_RANKER), cfg)
    seeds = [catalog, 3301, 3302]
    if catalog == 42:
        seeds = [42, *range(301, 311), *range(10001, 10021)]
    for seed in seeds:
        for version, frame in [("v2", v2), ("v3", v3)]:
            run = run_dynamic_simulation(
                frame, days=10, traffic_per_day=120, replications=30, seed=seed
            )
            pairs = run.daily.groupby(["replication", "scenario", "policy"]).utility.sum().unstack()
            delta = pairs.qrsbt_gate - pairs.base
            assert len(delta) == 90
            print(catalog, seed, version, delta.quantile(.10), delta.mean(),
                  (delta < 0).sum(), pairs.qrsbt_gate.mean())
```
