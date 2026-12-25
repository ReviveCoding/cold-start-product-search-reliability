# Cold-start ranking after the first click

Technical report · cold-start-product-search-reliability

A small rank change can determine which product earns its first click. That click affects later searches, including queries the promotion rule never touched. The catalog transfer study isolates this feedback by replaying policies on common simulated traffic.

## Information and intervention

Q-RSBT estimates behavioral evidence from query-compatible substitutes available at the scoring cutoff. It shrinks uncertain estimates toward category priors. The frontier ranker groups compatibility scores to the nearest thousandth and prioritizes a lower estimate of transfer value within groups. A fitted threshold targets mean displacement of 0.0095 with ties kept together. The budget is approximate. Queries without a positive warm ideal supply no calibration evidence.

In the earlier traffic study a first click added 0.0277 to 0.0416 to later scores. Even the lower end exceeded the maximum transfer of 0.01275. On 111 losing v2 pairs, immediate changes contributed +78 utility units and subsequent feedback contributed −1,198. This decomposition conditions on losing pairs and cannot estimate average utility.

## Paired catalog replay

Sum ten days of utility within each arm, then subtract base from gated for the same scenario and replication. Three scenarios and 30 replications yield 90 differences per run.

| Catalog | Utility p10, v2 to v3 | Losing pairs, v2 to v3 | v3 cold NDCG change |
| --- | ---: | ---: | ---: |
| 101 | −3.3 to 0 | 14 to 1 | +0.008677 |
| 104 | −17.3 to 0 | 30 to 0 | +0.005465 |
| 106 | −7.0 to +3 | 17 to 0 | +0.008502 |

These examples show why a zero tenth percentile can coexist with individual losses. Across catalogs 101 through 106, the reported loss counts sum to 111 for v2 and two for v3. Use the paired replay in the catalog study to reproduce the calculation. Only the configured synthetic smoke run on catalog 42 received the full 29-check decision. Transfer diagnostics do not extend that decision to other catalogs.

## Source record

- [Project documentation at d057bb5d2](https://github.com/ReviveCoding/cold-start-product-search-reliability/blob/d057bb5d2c9ab0cb79fc99c0af0f50a346d5e11e/README.md)
- [docs/catalog_transfer.md](https://github.com/ReviveCoding/cold-start-product-search-reliability/blob/d057bb5d2c9ab0cb79fc99c0af0f50a346d5e11e/docs/catalog_transfer.md)
- [docs/traffic_stability.md](https://github.com/ReviveCoding/cold-start-product-search-reliability/blob/d057bb5d2c9ab0cb79fc99c0af0f50a346d5e11e/docs/traffic_stability.md)
- [docs/catalog_ranking.md](https://github.com/ReviveCoding/cold-start-product-search-reliability/blob/d057bb5d2c9ab0cb79fc99c0af0f50a346d5e11e/docs/catalog_ranking.md)
- [docs/catalog_transfer.csv](https://github.com/ReviveCoding/cold-start-product-search-reliability/blob/d057bb5d2c9ab0cb79fc99c0af0f50a346d5e11e/docs/catalog_transfer.csv)
