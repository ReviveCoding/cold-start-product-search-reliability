from io import StringIO

import pandas as pd
import pytest

from product_search.policy.gate import GateConfig, compose_base_score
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
    for incorrect in ("other", None):
        mixed = frame.copy()
        mixed.loc[0, "base_ranker"] = incorrect
        with pytest.raises(ValueError, match="base ranker"):
            compose_base_score(mixed, GateConfig())


def test_category_scoring_preserves_small_probability_differences():
    frame, _ = _fixture("running shoes")
    result = compose_base_score(frame, GateConfig())
    assert result.behavior_component.tolist() == (
        (frame.behavior_score + frame.smoothed_ctr) / 2
    ).tolist()
    specific, _ = _fixture("trail running shoes")
    other = compose_base_score(specific, GateConfig())
    assert not result.behavior_component.equals(other.behavior_component)
