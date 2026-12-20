from types import SimpleNamespace

import pandas as pd

from product_search.retrieval.hybrid import hybrid_retrieve


def _products():
    return pd.DataFrame(
        [
            (2, "bag", "day", "Fox", "F1", 0),
            (4, "running_shoes", "road", "Zen", "Z1", 0),
            (5, "running_shoes", "trail", "Fox", "F2", 0),
            (6, "running_shoes", "trail", "Zen", "Z3", 0),
            (9, "bag", "day", "Zen", "Z3", 2),
        ],
        columns=["product_id", "category", "attribute", "brand", "model", "launch_block"],
    )


def _search(products, query, *, expand=True, cutoff=1, k=1):
    return hybrid_retrieve(
        query,
        products=products,
        bm25=SimpleNamespace(product_ids_=[2, 4, 5, 6, 9], score=lambda _: [8, 3, 2, 1, 0]),
        dense=SimpleNamespace(product_ids_=[9, 6, 5, 2, 4], score=lambda _: [0, .1, .2, .8, .3]),
        candidate_k=k,
        cutoff_block=cutoff,
        catalog_expansion=expand,
    )


def test_catalog_tail_preserves_prefix_scores_and_limits_new_ids():
    products = _products()
    query = "TRAIL running shoes"
    primary = _search(products, query, expand=False)
    result = _search(products, query)
    pd.testing.assert_frame_equal(result.head(len(primary)), primary)
    assert result.product_id.tolist() == [2, 5]
    assert result.retrieval_score.is_monotonic_decreasing
    assert result.iloc[1].candidate_source == "catalog"
    assert result.iloc[1].bm25_score == 2
    assert result.iloc[1].dense_score == 0.2
    assert _search(products, query, k=2).product_id.tolist() == [2, 4, 5, 6]
    pd.testing.assert_frame_equal(_search(products.iloc[::-1], query), result)


def test_model_resolution_and_attribute_expansion_are_cutoff_safe():
    products = _products()
    query = "Zen Z3"
    # The future listing is a name collision in another category.
    result = _search(products, query, k=2)
    assert result.product_id.tolist() == [2, 4, 6, 5]
    pd.testing.assert_frame_equal(_search(products.iloc[:-1], query, k=2), result)
    assert _search(products, query, cutoff=2).product_id.tolist() == [2]
    assert _search(products, "Zen Z3").product_id.tolist() == [2, 6]
    assert _search(products, "Fox F2", k=2).product_id.tolist() == [2, 4, 5, 6]


def test_partial_mentions_and_incomplete_catalog_leave_primary_unchanged():
    products = _products()
    for query in ("running", "shoe", "Zen", "Z3", ""):
        pd.testing.assert_frame_equal(
            _search(products, query), _search(products, query, expand=False)
        )
    partial = products.drop(columns=["model"])
    assert _search(partial, "running shoes").product_id.tolist() == [2]
