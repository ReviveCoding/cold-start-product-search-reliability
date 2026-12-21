from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..ranking.catalog import (
    CATALOG_RANKER, FRONTIER_RANKER, FRONTIER_WIDTH,
    balance_exposure, catalog_base_score, frontier_scores, protect_incumbent,
)
from .budget import has_exposure_budget, transfer_priority


@dataclass(frozen=True)
class GateConfig:
    semantic_threshold: float = 0.18
    confidence_threshold: float = 0.20
    compatibility_threshold: float = 0.45
    irrelevant_risk_threshold: float = 0.45
    min_support: int = 2
    max_boost: float = 0.015
    semantic_weight: float = 0.65
    behavior_weight: float = 0.35
    top_k: int = 10
    promotion_window: int = 5
    max_promotions_per_query: int = 1
    promotion_mode: str = "in_window"


def _percentile_by_query(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("query_id", sort=False)[column].rank(method="average", pct=True)


def compose_base_score(frame: pd.DataFrame, config: GateConfig) -> pd.DataFrame:
    # Unversioned snapshots predate catalog fusion, including those with context fields.
    if "base_ranker" in frame:
        result = catalog_base_score(frame, config.semantic_weight, config.behavior_weight)
        if "first_click_blocks" in result and result.base_ranker.eq(CATALOG_RANKER).all():
            rank = _canonical_descending_rank(result, "base_score")
            result["base_score"] = protect_incumbent(result, rank, config.top_k)
        return result
    result = frame.copy()
    semantic_component = _percentile_by_query(result, "semantic_rank_score")
    behavior_component = _percentile_by_query(result, "behavior_score")
    total_weight = max(config.semantic_weight + config.behavior_weight, 1e-12)
    result["semantic_component"] = semantic_component
    result["behavior_component"] = behavior_component
    result["base_score"] = (
        config.semantic_weight * semantic_component + config.behavior_weight * behavior_component
    ) / total_weight
    return result


def _canonical_descending_rank(
    frame: pd.DataFrame,
    score_column: str,
) -> pd.Series:
    """Return one-based query ranks with an explicit stable tie-break."""

    required = {"query_id", score_column}
    missing = sorted(required - set(frame.columns))

    if missing:
        raise ValueError(f"Canonical ranking missing columns: {missing}")

    # A request has no cross-query ties. Use the same score, product,
    # row ordering without constructing and sorting a temporary frame.
    if (
        "product_id" in frame and frame.query_id.nunique(dropna=False) == 1
        and frame[score_column].dtype == np.dtype("float64")
        and frame[score_column].notna().all()
    ):
        products = pd.to_numeric(frame.product_id, errors="raise")
        if products.isna().any():
            raise ValueError("Canonical ranking requires non-null product_id values.")
        order = np.lexsort((products.to_numpy(dtype="int64"), -frame[score_column].to_numpy()))
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(1, len(order) + 1)
        return pd.Series(ranks, index=frame.index)

    working = pd.DataFrame(
        {
            "query_id": frame["query_id"].to_numpy(),
            "_score": frame[score_column].to_numpy(),
            "_row_position": np.arange(
                len(frame),
                dtype=np.int64,
            ),
        },
        index=frame.index,
    )

    if "product_id" in frame.columns:
        product_id = pd.to_numeric(
            frame["product_id"],
            errors="raise",
        )

        if product_id.isna().any():
            raise ValueError("Canonical ranking requires non-null product_id values.")

        working["_tie_break"] = product_id.astype("int64")
    else:
        fingerprint_columns = sorted(column for column in frame.columns if column != score_column)

        working["_tie_break"] = pd.util.hash_pandas_object(
            frame.loc[:, fingerprint_columns],
            index=False,
        ).astype("uint64")

    ordered = working.sort_values(
        [
            "query_id",
            "_score",
            "_tie_break",
            "_row_position",
        ],
        ascending=[True, False, True, True],
        kind="mergesort",
    ).copy()

    ordered["_canonical_rank"] = ordered.groupby("query_id", sort=False).cumcount().add(1)

    rank_values = np.empty(
        len(working),
        dtype=np.int64,
    )

    rank_values[
        ordered["_row_position"].to_numpy(
            dtype=np.int64,
        )
    ] = ordered["_canonical_rank"].to_numpy(
        dtype=np.int64,
    )

    return pd.Series(
        rank_values,
        index=frame.index,
        dtype="int64",
    )


def prefix_frequency(frame: pd.DataFrame, config: GateConfig) -> dict[int, int]:
    """Count native prefix appearances on the frozen historical query set."""
    native = compose_base_score(frame, config)
    rank = _canonical_descending_rank(native, "base_score")
    return native.loc[rank.lt(config.top_k), "product_id"].value_counts().to_dict()


def apply_coverage_overreach_gate(frame: pd.DataFrame, config: GateConfig) -> pd.DataFrame:
    required = {
        "dense_score",
        "semantic_rank_score",
        "behavior_score",
        "zero_history",
        "qrsbt_confidence",
        "qrsbt_support",
        "qrsbt_compatibility",
        "qrsbt_irrelevant_probability",
        "qrsbt_ctr_lower",
        "qrsbt_purchase_lower",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Coverage-overreach gate missing columns: {missing}")
    if config.promotion_mode not in {"in_window", "boundary_entry_only"}:
        raise ValueError("promotion_mode must be one of: in_window, boundary_entry_only")

    if "query_id" not in frame or frame["query_id"].isna().any():
        raise ValueError("Coverage-overreach gate requires non-null query_id values")
    # A concatenated batch can reuse row labels. Address each candidate once.
    original_index = frame.index
    if not original_index.is_unique:
        frame = frame.reset_index(drop=True)
    result = compose_base_score(frame, config)
    cold = result["zero_history"] == 1
    semantic_ok = result["dense_score"] >= config.semantic_threshold
    confidence_ok = result["qrsbt_confidence"] >= config.confidence_threshold
    support_ok = result["qrsbt_support"] >= config.min_support
    compatibility_ok = result["qrsbt_compatibility"] >= config.compatibility_threshold
    relevance_risk_ok = result["qrsbt_irrelevant_probability"] <= config.irrelevant_risk_threshold
    eligible = (
        cold & semantic_ok & confidence_ok & support_ok & compatibility_ok & relevance_risk_ok
    )

    conservative_utility = 0.75 * result["qrsbt_ctr_lower"] + 0.25 * result["qrsbt_purchase_lower"]
    raw_boost = result["qrsbt_confidence"] * np.maximum(conservative_utility, 0.0)
    proposed_boost = np.where(eligible, np.minimum(raw_boost, config.max_boost), 0.0)
    result["base_rank"] = _canonical_descending_rank(
        result,
        "base_score",
    )
    frontier = (
        config.promotion_mode == "boundary_entry_only"
        and config.max_promotions_per_query == 1
        and "base_ranker" in result
        and result.base_ranker.isin([FRONTIER_RANKER, CATALOG_RANKER]).all()
    )
    if frontier:
        if result.base_ranker.eq(CATALOG_RANKER).all() and "prefix_count" in result:
            result = balance_exposure(result, config.top_k, config.promotion_window)
            result["base_rank"] = _canonical_descending_rank(result, "base_score")
        else:
            result["base_score"] = frontier_scores(result, config.top_k, config.promotion_window)
    if config.promotion_mode == "boundary_entry_only":
        in_promotion_window = result["base_rank"].gt(config.top_k) & result["base_rank"].le(
            config.top_k + config.promotion_window
        )
    else:
        in_promotion_window = result["base_rank"] <= (config.top_k + config.promotion_window)

    candidate_for_promotion = eligible & in_promotion_window & (proposed_boost > 0)
    viable = candidate_for_promotion
    protected = pd.Series(False, index=result.index)
    fit_rejected = pd.Series(False, index=result.index)
    boundary_entry_rejected = pd.Series(False, index=result.index)
    if frontier:
        # Even custom budgets cannot admit a reserve or cross the stable prefix.
        proposed_boost = np.minimum(proposed_boost, FRONTIER_WIDTH)
        query = result["query_id"]
        incumbent = result.loc[result.base_rank.eq(config.top_k)].set_index("query_id")
        # A cold-for-cold exchange adds no cold slot. Avoid replacing a
        # stronger match or spending the single slot on an unreachable item.
        protected = candidate_for_promotion & query.map(incumbent.zero_history).eq(1)
        matched = result.catalog_fit_level.ge(2) & result.catalog_fit_level.eq(
            query.map(incumbent.catalog_fit_level)
        )
        fit_rejected = candidate_for_promotion & ~protected & ~matched
        allowed = candidate_for_promotion & ~protected & matched
        boundary_entry_rejected = allowed & (result.base_score + proposed_boost).le(
            query.map(incumbent.base_score)
        )
        viable = allowed & ~boundary_entry_rejected

    # A bounded intervention budget prevents a large set of cold candidates from
    # simultaneously displacing warm, highly relevant products.  Selection is
    # deterministic so batch and serving paths remain reproducible.
    result["_proposed_boost"] = proposed_boost
    result["_promotion_priority"] = (
        result["_proposed_boost"]
        + 1e-3 * result.get("qrsbt_relevance_probability", 0.0)
        + 1e-6 * result["qrsbt_confidence"]
    )
    selected = pd.Series(False, index=result.index)
    eligible_rows = result.loc[viable].copy()
    if not eligible_rows.empty:
        sort_columns = ["query_id", "_promotion_priority"]
        ascending = [True, False]
        if "product_id" in eligible_rows.columns:
            sort_columns.append("product_id")
            ascending.append(True)
        eligible_rows = eligible_rows.sort_values(
            sort_columns,
            ascending=ascending,
            kind="mergesort",
        )
        chosen_index = (
            eligible_rows.groupby("query_id", sort=False)
            .head(config.max_promotions_per_query)
            .index
        )
        selected.loc[chosen_index] = True

    if config.promotion_mode == "boundary_entry_only" and selected.any():
        tentative_score = result["base_score"] + np.where(
            selected,
            proposed_boost,
            0.0,
        )
        tentative_rank = _canonical_descending_rank(
            result.assign(
                _tentative_score=tentative_score,
            ),
            "_tentative_score",
        )
        boundary_entry_rejected |= selected & tentative_rank.gt(config.top_k)
        selected = selected & ~boundary_entry_rejected

    budget_rejected = pd.Series(False, index=result.index)
    if frontier and "promotion_floor" in result:
        floor = result.promotion_floor
        if not np.isfinite(floor).all() or floor.nunique() > 1 or (floor < 0).any():
            raise ValueError("Invalid catalog promotion floor")
        budget_rejected = selected & transfer_priority(result).lt(floor)
        if "budget_reserve" in result and has_exposure_budget(result):
            budget_rejected &= ~result.budget_reserve.eq(1)
        selected &= ~budget_rejected
    result["boundary_entry_rejected"] = boundary_entry_rejected
    result["qrsbt_boost"] = np.where(selected, proposed_boost, 0.0)

    blocked = cold & (~compatibility_ok | ~relevance_risk_ok | ~semantic_ok)
    promotion_budgeted = candidate_for_promotion & ~selected
    outside_window = eligible & ~in_promotion_window
    shrunk = (
        cold
        & ~blocked
        & (result.qrsbt_support > 0)
        & (~eligible | promotion_budgeted | outside_window)
    )
    fallback = cold & ~blocked & (result.qrsbt_support == 0)
    result["gate_action"] = np.select(
        [selected, blocked, shrunk, fallback],
        ["BOOST", "BLOCK", "SHRINK", "FALLBACK"],
        default="NATIVE",
    )
    result["gate_reason"] = np.select(
        [
            selected,
            cold & ~semantic_ok,
            cold & ~relevance_risk_ok,
            cold & ~compatibility_ok,
            cold & ~support_ok,
            cold & ~confidence_ok,
            outside_window,
            promotion_budgeted,
            fallback,
        ],
        [
            "eligible_reliable_transfer",
            "semantic_threshold",
            "irrelevant_risk",
            "compatibility",
            "insufficient_support",
            "low_confidence",
            "outside_promotion_window",
            "promotion_budget",
            "no_substitute_support",
        ],
        default="native_history",
    )
    result = result.drop(columns=["_proposed_boost", "_promotion_priority"])
    if config.promotion_mode == "boundary_entry_only":
        result.loc[boundary_entry_rejected, "gate_reason"] = "no_top_k_entry"
        result.loc[protected, "gate_reason"] = "preserve_cold_slot"
        result.loc[fit_rejected, "gate_reason"] = "insufficient_catalog_fit"
        result.loc[budget_rejected, "gate_reason"] = "warm_exposure_budget"

    result["final_score"] = result["base_score"] + result["qrsbt_boost"]
    result.index = original_index
    return result
