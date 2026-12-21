from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from product_search.policy import gate
from product_search.policy.budget import fit_promotion_floor, transfer_priority
from product_search.ranking.catalog import CATALOG_RANKER, MARGIN_RANKER, frontier_scores


def _peers():
    return pd.DataFrame({
        "query_id": 1,
        "product_id": range(1, 7),
        "base_ranker": CATALOG_RANKER,
        "base_rank": range(1, 7),
        "base_score": [.97, .72, .70, .69, .676, .55],
        "catalog_fit_level": [3, 2, 2, 2, 2, 1],
        "semantic_rank_score": .4,
        "behavior_score": [.5, .4, .2, .15, .4, .6],
        "dense_score": .8,
        "zero_history": [0, 0, 0, 1, 1, 1],
        "qrsbt_confidence": [.85, .85, .85, .85, .95, 1.],
        "qrsbt_support": 4,
        "qrsbt_compatibility": .8,
        "qrsbt_irrelevant_probability": .05,
        "qrsbt_ctr_lower": .6,
        "qrsbt_purchase_lower": .4,
    })


def test_envelope_preserves_order_even_when_weaker_peers_predict_more_clicks():
    f = _peers()
    scores = frontier_scores(f, 3, 3)
    assert scores.is_monotonic_decreasing
    assert scores.between(0., 1.).all()
    assert scores.iloc[2] - scores.iloc[3] == pytest.approx(.005)
    assert scores.iloc[2] - scores.iloc[4] == pytest.approx(.012)
    assert scores.iloc[5] < .1
    assert frontier_scores(f, 3, 1).iloc[4] < .1
    other = f.assign(query_id=2, behavior_score=.2)
    combined = pd.concat([f, other], ignore_index=True).sample(frac=1, random_state=3)
    mixed = frontier_scores(combined, 3, 3).sort_index()
    np.testing.assert_array_equal(mixed.iloc[:6], scores)
    assert mixed.iloc[8] - mixed.iloc[9] == pytest.approx(.01)
    assert mixed.iloc[10] < .1
    short = f.iloc[:2]
    pd.testing.assert_series_equal(frontier_scores(short, 3, 3), short.base_score)


@pytest.fixture
def boundary(monkeypatch):
    # Exercise the intervention on explicit native scores.
    monkeypatch.setattr(gate, "compose_base_score", lambda frame, config: frame.copy())
    return gate.GateConfig(
        promotion_mode="boundary_entry_only", top_k=3, promotion_window=3, max_boost=.01275
    )


def test_single_warm_slot_and_only_reachable_competitors(boundary):
    f = _peers()
    f.loc[4, "behavior_score"] = .2
    result = gate.apply_coverage_overreach_gate(f, boundary)
    assert result.index[result.gate_action.eq("BOOST")].tolist() == [3]
    assert result.loc[4, "gate_reason"] == "no_top_k_entry"
    assert result.loc[5, "gate_reason"] == "insufficient_catalog_fit"
    for budget in (.01325, 1.):
        alt = gate.apply_coverage_overreach_gate(f, replace(boundary, max_boost=budget))
        pd.testing.assert_series_equal(result.base_score, alt.base_score)
        assert alt.nlargest(3, "final_score").product_id.tolist() == [1, 2, 4]
    f.loc[2, "zero_history"] = 1
    guarded = gate.apply_coverage_overreach_gate(f, boundary)
    assert guarded.loc[3, "gate_reason"] == "preserve_cold_slot"
    assert guarded.qrsbt_boost.eq(0).all()
    assert guarded.final_score.equals(guarded.base_score)


def test_v2_replay_and_reused_row_labels(boundary):
    f = _peers()
    v2 = gate.apply_coverage_overreach_gate(f.assign(base_ranker=MARGIN_RANKER), boundary)
    assert v2.base_score.equals(f.base_score)
    assert v2.qrsbt_boost.eq(0).all()
    second = f.assign(query_id=2)
    second.loc[2, "zero_history"] = 1
    batch = pd.concat([f, second])
    output = gate.apply_coverage_overreach_gate(batch, boundary)
    assert output.index.equals(batch.index)
    assert output.loc[output.qrsbt_boost.gt(0), "query_id"].tolist() == [1]
    assert output.loc[output.qrsbt_boost.gt(0), "product_id"].tolist() == [5]
    with pytest.raises(ValueError, match="non-null query_id"):
        gate.apply_coverage_overreach_gate(f.assign(query_id=None), boundary)


def test_pre_cutoff_warm_cost_and_indivisible_ties(boundary):
    # One displaced substitute costs 0.5 / (1 + 1/log2(3) + 0.5)
    # of its query's ideal DCG. Across 48 queries only one fits.
    batch = pd.concat([_peers().assign(query_id=i) for i in range(48)], ignore_index=True)
    batch.loc[batch.query_id.ge(2), "zero_history"] = 0
    batch.loc[batch.query_id.eq(0), "qrsbt_compatibility"] = 0.9
    proposals = gate.apply_coverage_overreach_gate(batch, boundary)
    history = batch.loc[batch.base_rank.le(3), ["query_id", "product_id"]].assign(
        time_block=1, relevance=2
    )
    repeated = pd.concat([history, history.assign(time_block=2)])
    floor = fit_promotion_floor(proposals, repeated, cutoff=3, top_k=3)
    pick = proposals.loc[proposals.qrsbt_boost.gt(0)]
    assert floor == transfer_priority(pick).max()
    assert floor == fit_promotion_floor(
        proposals.assign(relevance=0).sample(frac=1, random_state=1),
        history, cutoff=3, top_k=3
    )
    result = gate.apply_coverage_overreach_gate(batch.assign(promotion_floor=floor), boundary)
    assert result.loc[result.qrsbt_boost.gt(0), "query_id"].tolist() == [0]
    denied = result.loc[result.gate_reason.eq("warm_exposure_budget")]
    assert denied.query_id.tolist() == [1]
    single = batch.loc[batch.query_id.eq(1)].assign(promotion_floor=floor)
    assert gate.apply_coverage_overreach_gate(single, boundary).qrsbt_boost.eq(0).all()
    tied = proposals.assign(qrsbt_compatibility=.9)
    assert fit_promotion_floor(tied, history, cutoff=3, top_k=3) > floor
    assert fit_promotion_floor(result, history, cutoff=3, top_k=3) == 0
    with pytest.raises(ValueError, match="strictly earlier"):
        fit_promotion_floor(proposals, repeated, cutoff=2, top_k=3)
    with pytest.raises(ValueError, match="Invalid catalog"):
        gate.apply_coverage_overreach_gate(batch.assign(promotion_floor=batch.query_id), boundary)
