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
