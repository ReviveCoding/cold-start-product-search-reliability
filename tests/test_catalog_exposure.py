from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

from product_search.policy import gate
from product_search.policy.budget import fit_promotion_budget
from product_search.ranking.behavior import TemporalCalibratedBehaviorModel
from product_search.ranking.catalog import CATALOG_RANKER, FRONTIER_RANKER
from product_search.substitutes.qrsbt import QRSBT, QRSBTConfig


def peers():
    return pd.DataFrame({
        "product_id": range(1, 8), "query_id": 1, "query_text": "Books",
        "catalog_fit_level": 2, "base_ranker": CATALOG_RANKER,
        "base_score": [.9, .8, .7, .68, .67, .66, .65], "semantic_rank_score": .5,
        "zero_history": [0, 0, 0, 1, 0, 1, 1], "behavior_score": .5, "dense_score": .9,
        "qrsbt_support": 4, "qrsbt_confidence": .9, "qrsbt_compatibility": .9,
        "qrsbt_irrelevant_probability": .02, "qrsbt_ctr_lower": .4,
        "qrsbt_purchase_lower": .2, "prefix_count": 0, "past_first": [0, 0, 2, 0, 0, 0, 0],
    })


def test_exposure_uses_native_window_before_eligibility(monkeypatch):
    monkeypatch.setattr(gate, "compose_base_score", lambda f, c: f.copy())
    cfg = gate.GateConfig(top_k=3, promotion_window=2, promotion_mode="boundary_entry_only")
    f = peers()
    a = gate.apply_coverage_overreach_gate(f, cfg)
    assert a.nlargest(3, "base_score").product_id.tolist() == [1, 2, 5]
    assert a.nlargest(3, "final_score").product_id.tolist() == [1, 2, 4]
    assert a.loc[a.qrsbt_boost.gt(0), "native_rank"].tolist() == [4]
    zero = gate.apply_coverage_overreach_gate(f, replace(cfg, max_boost=0))
    pd.testing.assert_series_equal(a.base_score, zero.base_score)
    assert zero.base_score.equals(zero.final_score)
    f.loc[3, "qrsbt_confidence"] = 0
    denied = gate.apply_coverage_overreach_gate(f, cfg)
    assert denied.qrsbt_boost.eq(0).all()
    pd.testing.assert_series_equal(a.base_score, denied.base_score)
    # Archived snapshots retain their native boundary even with additional columns.
    archived = gate.apply_coverage_overreach_gate(f.assign(base_ranker=FRONTIER_RANKER), cfg)
    assert archived.nlargest(3, "base_score").product_id.tolist() == [1, 2, 3]


def test_tied_group_does_not_exhaust_budget_or_split_across_requests(tmp_path):
    # One slot fits in 48 queries at k=3. The top two proposals tie.
    batch = pd.concat([
        peers().assign(query_id=i, query_text=f"Group {i}", base_rank=range(1, 8))
        for i in range(48)
    ], ignore_index=True)
    batch["exposure_pressure"] = 0
    batch["qrsbt_boost"] = .01 * (batch.query_id.lt(3) & batch.product_id.eq(4))
    batch.loc[batch.query_id.eq(2), "qrsbt_compatibility"] = .8
    history = batch.loc[batch.base_rank.le(3)].assign(time_block=1, position=1, relevance=2)
    floor, backup = fit_promotion_budget(batch, history, cutoff=2, top_k=3)
    assert floor > 1000 and backup == {("group 2", 4)}
    model = QRSBT(QRSBTConfig())
    with pytest.raises(ValueError, match="cutoff"):
        model.fit_exposure({}, history, cutoff=1)
    model.fit_exposure({1: 3}, history, cutoff=2)
    model.budget_reserve_ = backup
    path = tmp_path / "transfer.joblib"
    joblib.dump(model, path)
    single = peers().assign(query_text="GROUP  2", query_id=-8)
    joblib.load(path).attach_exposure(single)
    assert single.budget_reserve.tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert single.past_first.tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert single.prefix_count.tolist() == [3, 0, 0, 0, 0, 0, 0]


def test_slate_forecast_is_pre_display_and_request_local():
    f = peers().assign(
        quality=np.linspace(.9, .3, 7), first_observed_age=2, smoothed_ctr=.25,
        query_brand_match=1, query_model_match=0, query_category_match=1,
        qrsbt_relevance_probability=.8, time_block=1, clicked=[1, 0, 1, 1, 0, 0, 0],
    )
    model = TemporalCalibratedBehaviorModel().fit(f, f.assign(time_block=2), ["quality"])
    preference = model.predict_proba(f)
    with pytest.raises(ValueError, match="chronological"):
        model.fit_response(f, f)
    model.fit_response(f, f.assign(time_block=2))
    np.testing.assert_array_equal(preference, model.preference(f))
    expected = model.predict_proba(f)
    other = f.assign(query_id=2, quality=.1)
    batch = pd.concat([f, other], ignore_index=True).assign(
        position=1, logging_propensity=1., clicked=1, relevance=3, purchased=1,
    ).sample(frac=1., random_state=5)
    pred = pd.Series(model.predict_proba(batch)[:, 1], index=batch.index)
    np.testing.assert_allclose(pred.loc[f.index], expected[:, 1], atol=1e-12, rtol=0)


def test_frontier_replay_ignores_exposure_budget_columns(monkeypatch):
    monkeypatch.setattr(gate, "compose_base_score", lambda f, c: f.copy())
    cfg = gate.GateConfig(top_k=3, promotion_window=2, promotion_mode="boundary_entry_only")
    f = peers().assign(
        base_ranker=FRONTIER_RANKER, base_score=[.9, .85, .7, .699, .697, .696, .695]
    )
    for floor, expected in [(898, 1), (1001, 0)]:
        result = gate.apply_coverage_overreach_gate(
            f.assign(promotion_floor=floor, exposure_pressure=1, budget_reserve=1), cfg
        )
        assert result.qrsbt_boost.gt(0).sum() == expected


def test_repeated_clicks_protect_only_a_warm_peer_in_the_same_tier():
    from product_search.ranking.catalog import protect_incumbent

    frame = peers().assign(first_click_blocks=[0, 0, 2, 0, 0, 0, 0])
    ranks = frame.product_id
    expected = frame.base_score.to_numpy(copy=True)
    expected[[1, 2]] = expected[[2, 1]]
    np.testing.assert_array_equal(protect_incumbent(frame, ranks, 3), expected)
    for field, value in [
        ("past_first", 4), ("first_click_blocks", 1),
        ("zero_history", 1), ("catalog_fit_level", 3),
    ]:
        changed = frame.copy()
        changed.loc[2, field] = value
        np.testing.assert_array_equal(protect_incumbent(changed, ranks, 3), frame.base_score)


def test_first_click_history_counts_blocks_and_resets_without_clicks():
    model = QRSBT(QRSBTConfig())
    history = pd.DataFrame({
        "time_block": [0, 0, 1, 2, 3], "position": [1, 1, 2, 1, 1],
        "query_text": ["Books", "books", "books", " BOOKS ", "Maps"],
        "product_id": 1, "clicked": [1, 1, 1, 1, 0],
    }, index=[0, 1, 0, 1, 0])
    candidates = peers().iloc[:1].copy()
    model.fit_exposure({}, history, cutoff=4)
    model.set_prefix_frequency({1: 5})
    model.attach_exposure(candidates)
    assert candidates.iloc[0][["past_first", "first_click_blocks", "prefix_count"]].tolist() == [3, 2, 5]
    model.fit_exposure({}, history.drop(columns="clicked"), cutoff=4)
    model.attach_exposure(candidates)
    assert candidates.first_click_blocks.eq(0).all()


def test_tied_warm_boundary_never_promotes_a_cold_peer_by_id():
    from product_search.ranking.catalog import protect_incumbent

    frame = peers().iloc[:4].assign(
        product_id=[9, 8, 2, 3], base_score=[.9, .8, .7, .7],
        first_click_blocks=[0, 0, 2, 0],
    )
    rank = gate._canonical_descending_rank(frame, "base_score")
    np.testing.assert_array_equal(protect_incumbent(frame, rank, 3), frame.base_score)
