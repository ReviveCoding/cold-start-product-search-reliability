import pandas as pd
import pytest

from product_search.ranking.context import CONTEXT_FEATURES, with_rank_context


def _fixture():
    products = pd.DataFrame(
        {
            "product_id": [7, 8, 9],
            "launch_block": [0, 1, 4],
            "category": ["sports_gear", "sports gear", "other"],
            "attribute": ["all terrain", "trail", ""],
            "brand": ["Example", "Example", "Other"],
            "model": ["X1", "X10", "Y2"],
        }
    )
    frame = pd.DataFrame(
        {
            "query_text": ["Example sports gear X10", "ALL-TERRAIN"],
            "query_category": ["original", "original"],
            "time_block": [2, 2],
            "product_id": [8, 7],
            "query_anchor_product_id": [7, 7],
        },
        index=[9, 4],
    )
    return frame, products


def test_rank_context_is_observable_and_preserves_input_order():
    frame, products = _fixture()
    enriched = with_rank_context(frame, products)
    assert enriched[CONTEXT_FEATURES].values.tolist() == [
        [1, 1, 0, 0, 1, 1, 0, 1],
        [1, 0, 1, 1, 1, 0, 1, 0],
    ]
    pd.testing.assert_frame_equal(enriched[frame.columns], frame)
    changed = frame.assign(relevance=[0, 3], clicked=[1, 0], query_category="unobserved")
    other = with_rank_context(changed.iloc[::-1], products.iloc[:2])
    pd.testing.assert_frame_equal(other.loc[frame.index, CONTEXT_FEATURES], enriched[CONTEXT_FEATURES])
    blank = with_rank_context(frame, products.assign(brand=None))
    assert not blank[["anchor_brand", "query_brand_match"]].values.any()


@pytest.mark.parametrize("column", ["product_id", "query_anchor_product_id"])
def test_reject_unknown_and_future_metadata(column):
    frame, products = _fixture()
    with pytest.raises(ValueError, match="Missing product"):
        with_rank_context(frame.assign(**{column: 999}), products)
    with pytest.raises(ValueError, match="unavailable"):
        with_rank_context(frame.assign(**{column: 9}), products)
