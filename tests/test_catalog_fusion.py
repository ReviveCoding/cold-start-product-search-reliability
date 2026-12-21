from io import StringIO

import pandas as pd
import pytest

from product_search.policy.gate import GateConfig, compose_base_score
from product_search.ranking.catalog import CATALOG_RANKER, MARGIN_RANKER, ORDINAL_RANKER
from product_search.ranking.context import infer_intent, with_rank_context


def _fixture(query):
    products = pd.DataFrame(
        {
            "product_id": [7, 8, 9, 10],
            "category": ["running_shoes"] * 3 + ["bags"],
            "model": ["X10", "X1", "F", "A"],
            "brand": ["Fox", "Fox", "Shop", "Shop"],
            "attribute": ["trail", "road", "trail", "road"],
            "launch_block": 0,
        }
    )
    frame = pd.DataFrame(
        {
            "query_id": 1, "query_text": query, "query_anchor_product_id": 7,
            "time_block": 2, "product_id": [7, 8, 9, 10], "zero_history": [1, 0, 1, 0],
            "quality": [.1, .99, .7, .9], "semantic_rank_score": [.1, .95, .2, .8],
            "behavior_score": [.05, .75, .2, .8], "smoothed_ctr": [.1, .7, .2, .5],
        }
    )
    return with_rank_context(frame, products), products


@pytest.mark.parametrize("query", ["Fox X10 running shoes", "Fox trail running shoes"])
def test_specific_product_beats_same_brand_without_requested_facet(query):
    frame, products = _fixture(query)
    result = compose_base_score(frame, GateConfig())
    assert result.loc[result.base_score.idxmax(), "product_id"] == 7
    assert infer_intent("Fox X10", products.iloc[1]) != "exact_model"
    assert infer_intent("Fox X10", products.iloc[0]) == "exact_model"
    assert result.base_score.between(0, 1).all()


def test_base_ignores_labels_gate_parameters_and_input_order():
    frame, _ = _fixture("running shoes")
    scores = compose_base_score(frame, GateConfig())
    changed = frame.assign(
        clicked=1, relevance=3, relation="exact", target_product_id=8, qrsbt_confidence=1.0,
        query_category="unknown", query_intent="unknown",
    )
    replay = pd.read_csv(StringIO(changed.to_csv(index=False))).iloc[::-1]
    other = compose_base_score(replay, GateConfig(top_k=2, max_boost=.9))
    pd.testing.assert_series_equal(scores.base_score, other.base_score.sort_index(), check_exact=True)
    tied = pd.concat([frame, frame.assign(product_id=frame.product_id + 10)], ignore_index=True)
    ranks = compose_base_score(tied, GateConfig()).base_score
    assert ranks.iloc[:4].tolist() == ranks.iloc[4:].tolist()


def test_archived_frames_use_original_percentiles_and_mixed_profiles_fail():
    frame, _ = _fixture("running shoes")
    old = frame.drop(columns="base_ranker")
    scores = compose_base_score(old, GateConfig())
    expected = .65 * old.semantic_rank_score.rank(pct=True) + .35 * old.behavior_score.rank(pct=True)
    pd.testing.assert_series_equal(scores.base_score, expected, check_names=False)
    for incorrect in ("other", None, ORDINAL_RANKER, MARGIN_RANKER):
        mixed = frame.copy()
        mixed.loc[0, "base_ranker"] = incorrect
        with pytest.raises(ValueError, match="base ranker"):
            compose_base_score(mixed, GateConfig())


def test_category_scoring_preserves_small_probability_differences():
    frame, _ = _fixture("running shoes")
    result = compose_base_score(frame, GateConfig())
    assert result.base_ranker.eq(CATALOG_RANKER).all()
    prior = compose_base_score(frame.assign(base_ranker=MARGIN_RANKER), GateConfig())
    pd.testing.assert_series_equal(result.base_score, prior.base_score, check_exact=True)
    assert result.behavior_component.tolist() == (
        (2 * frame.behavior_score + frame.smoothed_ctr) / 3
    ).tolist()
    specific, _ = _fixture("trail running shoes")
    other = compose_base_score(specific, GateConfig())
    assert not result.behavior_component.equals(other.behavior_component)


def test_v1_replay_retains_original_probabilities_and_score_scale():
    frame, _ = _fixture("running shoes")
    result = compose_base_score(frame.assign(base_ranker="catalog-ordinal-v1"), GateConfig())
    expected = (frame.behavior_score + frame.smoothed_ctr) / 2
    pd.testing.assert_series_equal(result.behavior_component, expected, check_names=False)
    assert result.base_score.tolist() == pytest.approx(
        [0.55 + 14 / 42, 0.55 + 14 / 40, 0.55 + 14 / 41, 14 / 43]
    )


def test_peer_margins_respond_to_evidence_without_reordering_or_cross_query_leakage():
    frame, _ = _fixture("running shoes")
    changed = frame.copy()
    changed.loc[2, "behavior_score"] += 0.15
    together = pd.concat([frame, changed.assign(query_id=2)], ignore_index=True)
    result = compose_base_score(together, GateConfig())
    first, second = (part.set_index("product_id") for _, part in result.groupby("query_id"))
    assert first.base_score.rank().equals(second.base_score.rank())
    assert second.at[9, "base_score"] > first.at[9, "base_score"]
    for pid in (7, 8, 10):
        assert first.at[pid, "base_score"] == second.at[pid, "base_score"]
    assert first.at[7, "base_score"] - first.at[10, "base_score"] >= 0.10


def test_equal_evidence_and_singletons_have_finite_bounded_scores():
    frame, _ = _fixture("running shoes")
    equal = frame.assign(quality=.5, semantic_rank_score=.4, behavior_score=.2, smoothed_ctr=.2)
    scores = compose_base_score(equal, GateConfig()).base_score
    assert scores.between(0, 1).all()
    assert scores.iloc[:3].nunique() == 1
    assert scores.iloc[0] > scores.iloc[3]
    assert compose_base_score(equal.iloc[:1], GateConfig()).base_score.iloc[0] == pytest.approx(.725)
