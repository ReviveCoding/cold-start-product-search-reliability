"""Near-tie ranking must not depend on machine-scale floating perturbations."""

import numpy as np
import pandas as pd

from product_search.retrieval.dense import DenseRetriever
from product_search.retrieval.hybrid import _percentile, hybrid_retrieve
from product_search.substitutes.qrsbt import QRSBT, QRSBTConfig


class _StubRetriever:
    def __init__(self, scores: np.ndarray):
        self.product_ids_ = np.array([3, 1, 2], dtype=int)
        self._scores = scores

    def score(self, query: str) -> np.ndarray:
        del query
        return self._scores


def test_percentile_treats_numerical_near_ties_as_ties():
    left = _percentile(np.array([0.7 + 1e-14, 0.7 - 1e-14, 0.9]))
    right = _percentile(np.array([0.7 - 1e-14, 0.7 + 1e-14, 0.9]))
    np.testing.assert_array_equal(left, right)
    assert left[0] == left[1]


def test_dense_search_uses_product_id_to_break_near_ties():
    dense = DenseRetriever()
    dense.product_ids_ = np.array([3, 1, 2], dtype=int)
    dense.score = lambda query: np.array([0.8 + 1e-14, 0.8 - 1e-14, 0.8])
    assert dense.search("x", k=3).product_id.tolist() == [1, 2, 3]


def test_hybrid_selection_is_invariant_to_sub_picounit_score_changes():
    products = pd.DataFrame({"product_id": [3, 1, 2], "launch_block": [0, 0, 0]})
    lexical = _StubRetriever(np.array([0.8, 0.8, 0.8]))

    def run(delta: float) -> pd.DataFrame:
        dense = _StubRetriever(np.array([0.8 + delta, 0.8 - delta, 0.8]))
        return hybrid_retrieve(
            "x",
            products=products,
            bm25=lexical,
            dense=dense,
            candidate_k=2,
        )

    left = run(1e-14)
    right = run(-1e-14)
    assert left.product_id.tolist() == [1, 2]
    assert right.product_id.tolist() == [1, 2]
    np.testing.assert_array_equal(left.retrieval_score, right.retrieval_score)


def _near_tie_neighbors(perturbation: float) -> tuple[int, ...]:
    product_ids = [4, 1, 3, 2]
    model = QRSBT(QRSBTConfig(neighbors=2, neighbor_candidates_multiplier=1))
    model.products_ = pd.DataFrame(
        {"category": ["audio"] * len(product_ids)},
        index=pd.Index(product_ids, name="product_id"),
    )
    model.product_ids_ = np.array(product_ids, dtype=int)
    model.product_id_to_idx_ = {
        product_id: i for i, product_id in enumerate(product_ids)
    }
    model.embeddings_ = np.array([
        [1.0, 1.0],
        [0.9 + perturbation, 1.0],
        [0.9 - perturbation, 1.0],
        [0.2, 0.4],
    ])
    model._fit_neighbor_graph(None)
    return tuple(model.neighbor_graph_[4][0].tolist())


def test_neighbor_graph_stable_under_float_perturbations():
    assert _near_tie_neighbors(1e-14) == (1, 3)
    assert _near_tie_neighbors(-1e-14) == (1, 3)
