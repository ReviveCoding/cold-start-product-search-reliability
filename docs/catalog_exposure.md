# Exposure and click calibration across catalogs

The [run ledger](exposure_runs.csv) covers 164 paired replays. The
[model ledger](exposure_models.csv) records 42 independently fitted
synthetic catalogs. The reference is [v3](catalog_transfer.md) at
`d057bb5d`. The proposed `catalog-exposure-v4` still misses the future
Brier limit on 106. It remains a research candidate.

## What changed

A product can collect clicks under several queries. One click contributes
0.0277 to 0.0416 to later rankings, more than the 0.01275 transfer cap.
The wide v3 prefix gaps also limit how much new evidence can improve an
item's position. A local promotion could therefore change neither the
eventual discovery count nor utility in the lower tail.

1. [Retrieval](../src/product_search/retrieval/hybrid.py) pools historical
   category votes by normalized query text. Repeated support must span
   two items and two blocks. A unique click leader needs two thirds of
   clicks or a corroborating impression lead of at least 25%. Shallow
   or conflicting results can use this category to find substitutes.
   A single explicit category takes precedence. An exact model stays
   eligible even when its substitute anchor changes.
2. Both policies use the [same base](../src/product_search/ranking/catalog.py).
   Prefix order stays fixed before feedback, with adjacent gaps of 0.02
   at depth ten. When a cold peer exists, the incumbent comes from the
   first ten warm items at or below the boundary in the same fit tier.
   Prefer fewer earlier first positions, then fewer appearances in the
   prefix of the frozen query set, then native rank. Only the first
   same-tier cold peer at native ranks 11 to 15 can compete. Its gap
   scales with native distance. These rules precede transfer eligibility.
3. Q-RSBT retains its learned relation, confidence, support, compatibility,
   risk and lower-value tests. At most one cold product can enter at ten.
   Each competing exposure discounts priority by 0.005 on the compatibility
   scale. The [warm budget](../src/product_search/policy/budget.py)
   uses the larger of fit grade and earlier observed incumbent grade.
   The 0.0095 allowance and 0.010 realized loss limit are unchanged.
   If a tie is too costly, smaller groups can use the remaining budget.
   No tie is split. On 909 this raised cold lift from 0.004081 to 0.010106.
4. The [click forecast](../src/product_search/ranking/slate.py) separates
   native ranking preference from expected click probability on a slate.
   It uses predicted match, historical CTR, age and relative quality.
   It averages ties and shrinks the Platt adjustment by validation support.
   Current position, logging propensity, labels and numerical IDs are not
   predictors. The API exposes the same pre-display forecast as the audit.
   Ranking retains the original preference signal. Its separate future
   metrics are in the model ledger. Logged slates carry recorded intent
   and category. Serving infers these from the query and retrieval anchor.
   Logged calibration does not establish calibration on live traffic.

## Results

Each replay uses three scenarios and 30 replications. The unit of
comparison is ten-day total utility in one scenario and replication.
The p10 value uses the 90 within-run differences. Absolute utility is
the mean gated total, without subtraction. The release threshold stays
at zero. Reused catalogs and traffic make the runs dependent.

| Panel | Runs | Minimum p10 | Losing pairs | Mean gated utility |
|---|---:|---:|---:|---:|
| Smoke | 1 | 15.0 | 0 / 90 | 1,303.60 |
| Original traffic on 42 | 30 | 13.9 | 0 / 2,700 | 1,301.55 |
| Original changed catalogs | 78 | 7.9 | 5 / 7,020 | 1,367.79 |
| Subset with v3 p10 equal to zero | 37 | 8.9 | 1 / 3,330 | 1,462.27 |
| Additional traffic on 42 | 10 | 14.0 | 0 / 900 | 1,302.35 |
| Catalogs 901 to 910 | 30 | 9.9 | 1 / 2,700 | 1,310.21 |
| Catalogs 911 to 915 | 15 | 1.0 | 14 / 1,350 | 1,553.67 |

Every matched original run gained absolute utility. Original traffic
averaged 1,288.86 in v2 and 1,285.79 in v3. Of the 15.76 gain over v3,
9.71 came from the base and 6.06 from the paired increment, rounded
separately. The worst individual pair on a changed catalog fell from
−8 to −9 despite the lower frequency of losses. The worst new pair was
−11. There were no increases relative to the new base in either
irrelevant exposure or false warm-up in any replay.

### Controlled comparisons

The following ablations reuse the original traffic draws. The prefix-only
variant changes v3 spacing to 0.02. The third row fits the new boundary
and budget to the original candidate set. The last adds category history.

| Variant | Mean utility on 30 traffic runs | Mean utility on 78 catalog runs | Catalog p10 at or below zero | Irrelevant exposure increases | False warm-up increases |
|---|---:|---:|---:|---:|---:|
| v3 | 1,285.79 | 1,271.40 | 37 | 3 | 6 |
| v3 with narrower spacing | 1,287.09 | 1,273.89 | 42 | 6 | 11 |
| New boundary and budget on v3 retrieval | 1,301.55 | 1,315.09 | 0 | 4 | 6 |
| All changes | 1,301.55 | 1,367.79 | 0 | 0 | 0 |

The boundary change resolved the zero p10 cases. Category history resolved
the exposure regressions. Ambiguous names included Mosaic K140, Aster
A110, Orion R167 and Orion A120. Earlier clicks favored the corrected
category in 12/14, 13/17, 10/12 and 15/16 cases, respectively.

On 42, final NDCG@10 remained 0.920210 with cold lift 0.016288 and warm
change −0.009135. Across the 26 previous changed catalogs, final NDCG
rose on 17, tied on six and fell on three. The mean change was +0.006908.
To separate ranking from the changing ideal list, the model ledger also
scores both policies on the union of their retrieved items, with missing
items after all retrieved ones. The difference on 702 changes from
−0.016427 to +0.000820. The common-pool differences on 706 and 710 remain
−0.000152 and −0.001366. On 706, expansion for Aster D153 concentrated
on one attribute. On 710, the last slot on a broad running shoes query
lost an exact match. The union comparison is diagnostic only.

## Qualification limits

The fixed smoke configuration passed all 29 gates on Python 3.11 and
3.13. An earlier run took 170.4 ms at p95, above the 150 ms limit.
After reducing repeated joins and sorts the two runs measured 123.5 ms
and 82.2 ms, respectively. Latency depends on concurrent CPU load.
The [release evaluator](../src/product_search/policy/release.py), smoke
configuration, simulator, historical reports and V5 decision are unchanged.

For other catalogs the ledger covers 20 model and dynamic checks plus
five independent known-propensity checks. Serving and sensitivity were
qualified on 42 only. Catalogs 901 to 910 informed the budget revision.
The last five were reserved for a further check. The earlier 801 to 810
panel is now development data. No scoring branch reads the seed.

On the 27 previously seen catalogs, mean future Brier fell from 0.140389
to 0.136642, ECE from 0.029871 to 0.025784 and AUC rose from 0.762138 to
0.778064. On the 15 additional catalogs the respective new means were
0.137688, 0.024352 and 0.772204. Catalogs 701 and 704 reached Brier
0.148233 and 0.149737. ECE on 807 reached 0.041808.

- On 106, future Brier improved from 0.161506 to 0.154723, above 0.15.
  Replaying the generator for diagnosis reproduced all 6,912 events.
  Among 859 audit rows there were 197 clicks against 177.64 expected.
  The 474 events with underlying probability at most 0.20 accounted for
  56 against 33.22 expected. Even the generating probabilities scored
  0.152735 on these 859 observed outcomes. This is a sample result, not
  a lower bound. A forecast using observed placement and logging
  propensity reached 0.149922. Those inputs are unavailable before
  display and were excluded from qualification.
- The independent 5,000-row policy laboratory on 807 yielded effective
  sample size 2,690.50 against 3,000 required. On 808 the doubly robust
  interval [0.609213, 0.641432] missed the known value 0.641700.
  The lab generates its own logging policy, candidate policy and rewards.
  Changing the catalog model cannot alter these two checks.

## Reproduction

Use the pinned CPU environment and [local commands](catalog_ranking.md#reproduction).
For each catalog in [the model ledger](exposure_models.csv), change only
`seed` and `output_dir` in a copy of `configs/smoke.yaml`. Run
`python scripts/run_model_stage.py --config <copy>`. Read the resulting
`ranked_test.csv` with pandas. For each traffic seed in the run ledger,
use the [unchanged replay procedure](catalog_transfer.md#reproduction)
directly on that file. Recompute policy diagnostics using
`python scripts/run_ope_validation.py --seed <catalog> --rows 5000`.
For v3 comparisons use the archived code and its original retrieved
candidates. Relabeling a new snapshot cannot reproduce an old catalog.
