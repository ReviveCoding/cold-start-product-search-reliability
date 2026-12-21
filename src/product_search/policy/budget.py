"""Calibrate one promotion floor per catalog on pre-cutoff demand."""
from __future__ import annotations

import numpy as np
import pandas as pd


# Leave a 5% reserve against the 1% warm DCG allowance. The release
# evaluator independently measures the realized change on held-out data.
WARM_COST_BUDGET = 0.0095


def transfer_priority(frame: pd.DataFrame) -> pd.Series:
    """Compare compatibility to a thousandth, then conservative transfer value."""
    value = frame.qrsbt_confidence * (
        0.75 * frame.qrsbt_ctr_lower + 0.25 * frame.qrsbt_purchase_lower
    )
    tier = (1000 * frame.qrsbt_compatibility).round()
    return tier + value.clip(0, 1).round(8) / 2


def fit_promotion_floor(
    proposals: pd.DataFrame, history: pd.DataFrame, *, cutoff: int, top_k: int
) -> float:
    """Price displaced warm slots using historical judgments only.

    Proposals come from scoring known queries on the available catalog.
    Only the scalar floor survives into serving. Repeated historical
    impressions of one product count once in a query's ideal list.
    """
    if not history.time_block.lt(cutoff).all():
        raise ValueError("Promotion calibration requires strictly earlier blocks")
    keys = ["query_id", "product_id"]
    past = history[keys + ["relevance"]].dropna().drop_duplicates(keys)
    warm = proposals.loc[proposals.zero_history.eq(0), keys]
    observed = past.merge(warm, on=keys, validate="one_to_one")
    rank = observed.groupby("query_id").relevance.rank(method="first", ascending=False)
    gain = (np.exp2(observed.relevance) - 1) / np.log2(1 + rank)
    ideal = gain.where(rank <= top_k, 0).groupby(observed.query_id).sum()
    ideal = ideal[ideal > 0]

    picks = proposals.loc[
        proposals.qrsbt_boost.gt(0) & proposals.query_id.isin(ideal.index)
    ]
    if picks.empty:
        return 0.0
    # A matched substitute has gain 3. Charge gain 7 for a top fit.
    cost = (np.exp2(picks.catalog_fit_level) - 1) / np.log2(top_k + 1)
    cost = cost / picks.query_id.map(ideal) / len(ideal)
    # A tied group must clear the budget together. A single request cannot
    # break ties by looking at the other queries in its scoring batch.
    spend = cost.groupby(transfer_priority(picks)).sum().sort_index(ascending=False).cumsum()
    if spend.iloc[-1] <= WARM_COST_BUDGET:
        return 0.0
    affordable = spend.index[spend <= WARM_COST_BUDGET]
    return float(affordable[-1]) if len(affordable) else 1001.0
