"""Observable catalog fit and evidence-normalized ordinal fusion."""
from __future__ import annotations

import numpy as np
import pandas as pd


ORDINAL_RANKER = "catalog-ordinal-v1"
CATALOG_RANKER = "catalog-margin-v2"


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
        if not legacy and not versions.eq(CATALOG_RANKER).fillna(False).all():
            raise ValueError("Mixed or unsupported base ranker in snapshot")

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
        probability = (frame.behavior_score + frame.smoothed_ctr) / 2
    else:
        # Give the temporally calibrated estimate more weight than item CTR,
        # which can be based on just a few prior impressions.
        probability = (2 * frame.behavior_score + frame.smoothed_ctr) / 3
    conditional = (balanced("behavior_score") + balanced("smoothed_ctr")) / 2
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
