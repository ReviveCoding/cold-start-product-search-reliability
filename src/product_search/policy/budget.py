"""Calibrate one promotion floor per catalog on pre-cutoff demand."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ranking.catalog import CATALOG_RANKER


# Leave a 5% reserve against the 1% warm DCG allowance. The release
# evaluator independently measures the realized change on held-out data.
WARM_COST_BUDGET = 0.0095


def has_exposure_budget(frame: pd.DataFrame) -> bool:
    return (
        "exposure_pressure" in frame
        and "base_ranker" in frame
        and frame.base_ranker.eq(CATALOG_RANKER).all()
    )


def transfer_priority(frame: pd.DataFrame) -> pd.Series:
    """Compare compatibility to a thousandth, then conservative transfer value."""
    value = frame.qrsbt_confidence * (
        0.75 * frame.qrsbt_ctr_lower + 0.25 * frame.qrsbt_purchase_lower
    )
    tier = (1000 * frame.qrsbt_compatibility).round()
    # Each competing exposure discounts compatibility by half a point.
    pressure = frame.exposure_pressure if has_exposure_budget(frame) else 0
    return (tier + value.clip(0, 1).round(8) / 2 - 5 * pressure).clip(lower=0)


def fit_promotion_floor(
    proposals: pd.DataFrame, history: pd.DataFrame, *, cutoff: int, top_k: int
) -> float:
    """Retain the one-threshold rule for historical snapshots."""
    return fit_promotion_budget(proposals, history, cutoff=cutoff, top_k=top_k)[0]


def fit_promotion_budget(
    proposals: pd.DataFrame, history: pd.DataFrame, *, cutoff: int, top_k: int
) -> tuple[float, set[tuple[str, int]]]:
    """Price displaced warm slots using historical judgments only.

    Proposals come from scoring known queries on the available catalog.
    Repeated historical impressions of one product count once in a query's
    ideal list. Under the exposure model, retain additional affordable groups
    by normalized text and item so the rule also works with online query IDs.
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
        return 0.0, set()
    # A matched substitute has gain 3. Charge gain 7 for a top fit.
    grade = picks.catalog_fit_level
    if has_exposure_budget(proposals):
        incumbent = proposals.loc[proposals.base_rank.eq(top_k), keys]
        evidence = incumbent.merge(observed, on=keys).set_index("query_id").relevance
        grade = np.maximum(grade, picks.query_id.map(evidence).fillna(0))
    cost = (np.exp2(grade) - 1) / np.log2(top_k + 1)
    cost = cost / picks.query_id.map(ideal) / len(ideal)
    # A tied group must clear the budget together. A single request cannot
    # break ties by looking at the other queries in its scoring batch.
    priority = transfer_priority(picks)
    groups = cost.groupby(priority).sum().sort_index(ascending=False)
    spend = groups.cumsum()
    if spend.iloc[-1] <= WARM_COST_BUDGET:
        return 0.0, set()
    affordable = spend.index[spend <= WARM_COST_BUDGET]
    floor = float(affordable[-1]) if len(affordable) else 1001.0
    if not has_exposure_budget(proposals):
        return floor, set()
    remaining = WARM_COST_BUDGET - groups.loc[affordable].sum()
    # A large tie can block the entire tail. Never split the tie or raise
    # the budget. Consider smaller groups in descending order instead.
    extra = []
    for level, charge in groups.iloc[len(affordable):].items():
        if charge <= remaining:
            remaining -= charge
            extra.append(level)
    saved = picks.loc[priority.isin(extra)]
    text = saved.query_text.str.casefold().str.split().str.join(" ")
    return floor, set(zip(text, saved.product_id, strict=True))
