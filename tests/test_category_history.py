from types import SimpleNamespace

import pandas as pd

from product_search.retrieval.bm25 import BM25Retriever
from product_search.retrieval.hybrid import hybrid_retrieve


def test_history_resolves_a_name_collision_without_using_future_clicks(tmp_path):
    import joblib

    products = pd.DataFrame(
        [
            (1, "bag", "travel", "Owl", "A1", 0),
            (2, "coffee", "dark", "Owl", "A1", 0),
            (3, "coffee", "decaf", "Hare", "A2", 1),
            (4, "bag", "school", "Doe", "D3", 1),
        ],
        columns=["product_id", "category", "attribute", "brand", "model", "launch_block"],
    )
    products["title"] = products.brand + " " + products.model + " " + products.category
    queries = pd.DataFrame({"query_id": [7, 8], "query": ["Owl a1", "OWL  A1"]})
    prior = pd.DataFrame({
        "query_id": [7, 8, 7, 7, 8, 8],
        "product_id": [2, 3, 1, 4, 1, 4],
        "clicked": [1, 1, 0, 0, 1, 1],
        "time_block": [0, 1, 1, 1, 2, 3],
    })
    bm25 = BM25Retriever().fit(products)
    bm25.fit_category_history(products, queries, prior, cutoff=2)
    path = tmp_path / "bm25.joblib"
    joblib.dump(bm25, path)
    restored = joblib.load(path)
    dense = SimpleNamespace(product_ids_=[1, 2, 3, 4], score=lambda _: [1, .5, .2, .3])

    def retrieve(query, cutoff):
        return hybrid_retrieve(
            query, products=products, bm25=restored, dense=dense, candidate_k=1,
            cutoff_block=cutoff, catalog_expansion=True,
        )

    assert restored.category_history_ == {"owl a1": "coffee"}
    resolved = retrieve("Owl A1", 2)
    assert resolved.product_id.tolist() == [1, 2]
    assert resolved.query_anchor_product_id.eq(2).all()
    assert "query_anchor_product_id" not in retrieve("Owl A1", 1)
    assert "query_anchor_product_id" not in retrieve("new query", 2)
    restored.fit_category_history(products, queries, prior, cutoff=4)
    assert not restored.category_history_
    assert "query_anchor_product_id" not in retrieve("Owl A1", 4)


def test_unresolved_model_prefers_a_supported_attribute_from_prior_blocks():
    products = pd.DataFrame({
        "product_id": [1, 2, 3], "category": "bag", "launch_block": 0,
        "attribute": ["school", "travel", "travel"], "brand": "Owl",
        "title": ["Owl A1", "Owl A2", "Owl A3"], "model": ["A1", "A2", "A3"],
    })
    query = pd.DataFrame({"query_id": [1], "query": ["Owl A9"]})
    prior = pd.DataFrame({
        "query_id": 1, "product_id": [2, 1, 3, 2, 3], "time_block": [0, 0, 1, 2, 2],
        "clicked": [1, 0, 1, 0, 0], "position": [1, 3, 2, 7, 6],
    }, index=[0, 1, 0, 0, 1])
    model = BM25Retriever().fit(products)
    model.fit_category_history(products, query, prior, cutoff=2)
    assert model.attribute_history_ == {"owl a9": "travel"}
    result = hybrid_retrieve(
        "Owl A9", products=products, bm25=model,
        dense=SimpleNamespace(product_ids_=[1, 2, 3], score=lambda _: [1, .5, .2]),
        candidate_k=2, cutoff_block=2, catalog_expansion=True,
    )
    assert result.query_anchor_product_id.eq(2).all()
    model.fit_category_history(products, query, prior, cutoff=3)
    assert not model.attribute_history_
