"""Observable catalog fit and evidence-normalized ordinal fusion."""
from __future__ import annotations

import numpy as np
import pandas as pd


ORDINAL_RANKER = "catalog-ordinal-v1"
MARGIN_RANKER = "catalog-margin-v2"
FRONTIER_RANKER = "catalog-frontier-v3"
CATALOG_RANKER = "catalog-exposure-v4"
# The fixed width keeps the base independent of the transfer budget.
FRONTIER_WIDTH = 0.015


def _fit_levels(frame: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Resolve lexical constraints first, using the retrieval anchor for model queries."""
    query = frame["query_id"]
    model = frame.query_model_match.eq(1) & frame.query_brand_match.eq(1)
    category = frame.query_category_match.eq(1)
    facet = category & frame.query_attribute_match.eq(1)
    has_facet = facet.groupby(query).transform("max")
    has_category = category.groupby(query).transform("max")
    has_model = model.groupby(query).transform("max")
    branded = category & frame.query_brand_match.eq(1) & (~has_facet | facet) & ~has_model
    anchor = frame.anchor_category.eq(1)
    related = np.where(has_category, category, anchor)
    match = np.where(
        has_category, category & (~has_facet | facet), anchor & frame.anchor_attribute.eq(1)
    )
    levels = np.select([model | branded, match, related], [3, 2, 1], default=0)
    return levels, has_category & ~has_facet & ~has_model


def catalog_base_score(
    frame: pd.DataFrame, semantic_weight: float, behavior_weight: float
) -> pd.DataFrame:
    """Rank peers on two independent axes before applying the bounded transfer policy.

    On broad queries retain calibrated click differences. On specific queries average the
    pooled and history-conditional empirical ranks of each behavioral signal. Catalog
    quality and the learned semantic margin use a common scale for all peers.
    """
    legacy = False
    if "base_ranker" in frame:
        versions = frame["base_ranker"]
        legacy = versions.eq(ORDINAL_RANKER).fillna(False).all()
        if versions.nunique(dropna=False) > 1 or not versions.isin(
            [ORDINAL_RANKER, MARGIN_RANKER, FRONTIER_RANKER, CATALOG_RANKER]
        ).all():
            raise ValueError("Mixed or unsupported base ranker in snapshot")

    # Visibility is slate dependent. Use the native preference for ranking
    # so adding a reserve cannot change a peer's preference estimate.
    preference = (
        "native_preference" if "native_preference" in frame else "behavior_score"
    )
    level, broad = _fit_levels(frame)
    peers = [frame.query_id, level]

    def percentile(column: str, *, conditional: bool = False) -> pd.Series:
        keys = [*peers, frame.zero_history] if conditional else peers
        return frame[column].groupby(keys, sort=False).rank(pct=True, method="average")

    def balanced(column: str) -> pd.Series:
        return (percentile(column) + percentile(column, conditional=True)) / 2

    semantic = (percentile("semantic_rank_score") + percentile("quality")) / 2
    # On broad category searches, ranking a small difference in click probability
    # as a large percentile gap can amplify the feedback from early clicks.
    if legacy:
        probability = (frame[preference] + frame.smoothed_ctr) / 2
    else:
        # Give the temporally calibrated estimate more weight than item CTR,
        # which can be based on just a few prior impressions.
        probability = (2 * frame[preference] + frame.smoothed_ctr) / 3
    conditional = (balanced(preference) + balanced("smoothed_ctr")) / 2
    behavior = probability.where(broad, conditional)
    utility = (semantic_weight * semantic + behavior_weight * behavior) / (
        semantic_weight + behavior_weight
    )
    # Lexicographic level and within-level utility. The reciprocal discount
    # preserves larger differences at the head and is independent of the gate.
    # A decimal CSV round trip must not turn numerically equal utilities into unequal ranks.
    utility = utility.round(12)
    ordinal = (level + utility).groupby(frame.query_id).rank(
        ascending=False, method="average"
    )
    if legacy:
        prior = np.take([0.0, 0.34, 0.55, 0.65], level)
        score = prior + 0.35 * 40.0 / (39.0 + ordinal)
    else:
        # Retain the strength of evidence separating peers, even at equal
        # ordinal distances. A constant peer group ties at its maximum.
        group = utility.groupby(peers, sort=False)
        low = group.transform("min")
        span = group.transform("max") - low
        relative = ((utility - low) / span.where(span > 0)).fillna(1.0)
        # Keep at least 0.10 between levels even when adjacent groups
        # span their full ranges. Unmatched products receive no fit credit.
        prior = np.take([0.0, 0.10, 0.375, 0.65], level)
        discount = 40.0 / (39.0 + ordinal)
        score = prior + 0.35 * (2 * discount + relative * (level > 0)) / 3
    if not np.isfinite(score).all():
        raise ValueError("Non-finite catalog ranking score")
    return frame.assign(
        catalog_fit_level=level, semantic_component=semantic,
        behavior_component=behavior, base_score=score,
    )


def frontier_scores(frame: pd.DataFrame, top_k: int, window: int) -> pd.Series:
    """Separate the stable prefix from peers competing for the last position.

    Both policies use the same margins. Only native evidence enters this
    calculation. The ordering within a query is preserved, including the
    canonical tie break used to construct base_rank.
    """
    # A query has one boundary. Work on its ordered row positions directly
    # to avoid materializing joins and full-frame index realignments per request.
    rank = frame.base_rank.to_numpy()
    score = frame.base_score.to_numpy(dtype=float)
    signal = "native_preference" if "native_preference" in frame else "behavior_score"
    preference = frame[signal].to_numpy()
    tier = frame.catalog_fit_level.to_numpy()
    adjusted = score.copy()
    for rows in frame.groupby("query_id", sort=False).indices.values():
        if len(rows) < top_k:
            continue
        ordered = rows[np.argsort(rank[rows])]
        head, last = ordered[:top_k - 1], ordered[top_k - 1]
        adjusted[head] = 1.0 - (rank[head] - 1) / (2.0 * top_k)
        adjusted[last] = 0.375
        tail = ordered[top_k:]
        adjusted[tail] *= 0.10
        window_rows = tail[:window]
        peers = window_rows[tier[window_rows] == tier[last]]
        gap = np.maximum(score[last] - score[peers], 0.0)
        advantage = np.maximum(preference[peers] - preference[last], 0.0)
        # Preserve half the gap and a nondecreasing residual down the list.
        residual = np.maximum(0.5 * gap - 0.35 / 3 * advantage, 0.0)
        distance = 0.5 * gap + np.minimum.accumulate(residual[::-1])[::-1]
        near = distance <= FRONTIER_WIDTH
        adjusted[peers[near]] = 0.375 - distance[near]
    return pd.Series(adjusted, index=frame.index, name="base_score")


def protect_incumbent(frame: pd.DataFrame, rank: pd.Series, top_k: int) -> np.ndarray:
    """Keep a repeatedly clicked boundary item in the native warm prefix."""
    score = frame.base_score.to_numpy(copy=True)
    blocks = frame.first_click_blocks.to_numpy()
    strong = (blocks >= 2) & (2 * blocks > frame.past_first.to_numpy())
    if not strong.any():
        return score
    warm = frame.zero_history.to_numpy() == 0
    tier = frame.catalog_fit_level.to_numpy()
    order = rank.to_numpy()
    for rows in frame.groupby("query_id", sort=False).indices.values():
        ordered = rows[np.argsort(order[rows])]
        if len(ordered) < top_k:
            continue
        last = ordered[top_k - 1]
        if warm[last] and strong[last] and tier[last] >= 2:
            prefix = ordered[:top_k - 1]
            peers = prefix[
                warm[prefix] & (tier[prefix] == tier[last]) & (blocks[prefix] == 0)
            ]
            if len(peers):
                other = peers[-1]
                # An equal score would let the product-id tie break move a
                # third item across the boundary, including a cold item.
                if any(np.count_nonzero(score[rows] == score[i]) > 1 for i in (last, other)):
                    continue
                score[last], score[other] = score[other], score[last]
    return score


def balance_exposure(frame: pd.DataFrame, top_k: int, window: int) -> pd.DataFrame:
    """Choose a warm peer before checking any candidate's transfer eligibility.

    Keep the native prefix. Within a matched tier, favor a warm item with
    fewer past first impressions and fewer other prefix appearances. Only
    the first native cold peer inside the original window can challenge it.
    """
    # Index by row position so batch and single-request paths share one
    # tie break and avoid building temporary query-to-product joins.
    rank = frame.base_rank.to_numpy()
    tier = frame.catalog_fit_level.to_numpy()
    cold = frame.zero_history.to_numpy() == 1
    prefix = frame.prefix_count.to_numpy()
    first = frame.past_first.to_numpy()
    pressure = prefix.astype(float, copy=True)
    score = frontier_scores(frame, top_k, window).to_numpy(copy=True)
    head = rank < top_k
    score[head] = 0.65 + 0.20 * (top_k - 1 - rank[head]) / top_k
    for rows in frame.groupby("query_id", sort=False).indices.values():
        if len(rows) < top_k:
            continue
        tail = rows[np.argsort(rank[rows])][top_k - 1:]
        incumbent = tail[0]
        if cold[incumbent] or tier[incumbent] < 2:
            continue
        peers = tail[tier[tail] == tier[incumbent]]
        warm = peers[~cold[peers]][:top_k]
        winner = warm[np.lexsort((rank[warm], prefix[warm], first[warm]))[0]]
        pressure[rows] += prefix[winner] + first[winner]
        challengers = peers[cold[peers] & (rank[peers] <= top_k + window)]
        if len(challengers):
            challenger = challengers[0]
            score[tail] = 0.10 / (1 + 0.005 * rank[tail])
            score[winner] = 0.375
            score[challenger] = 0.375 - 0.01 * (rank[challenger] - top_k) / window
    return frame.assign(base_score=score, exposure_pressure=pressure, native_rank=rank)
