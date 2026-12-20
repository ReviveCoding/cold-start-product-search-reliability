import joblib
import numpy as np
import pandas as pd
import pytest

from product_search.provenance import atomic_joblib_dump
from product_search.retrieval.bm25 import BM25Retriever
from product_search.retrieval.dense import DenseRetriever


@pytest.mark.parametrize("constructor", [BM25Retriever, DenseRetriever])
def test_retrieval_preserves_fit_without_process_addresses(tmp_path, constructor):
    products = pd.DataFrame(
        {"product_id": [1, 2, 3], "title": ["sea salt", "fine salt", "tea leaves"]}
    )
    model = constructor().fit(products)
    probe = "fine sea salt"
    reference = model.score(probe)
    vectorizer = model.vectorizer_
    first = tmp_path / "first.joblib"
    second = tmp_path / "second.joblib"
    vectorizer._stop_words_id = 12345
    atomic_joblib_dump(first, model)
    assert model.vectorizer_ is vectorizer and vectorizer._stop_words_id == 12345
    vectorizer._stop_words_id = 987654321
    atomic_joblib_dump(second, model)
    assert first.read_bytes() == second.read_bytes()
    restored = joblib.load(first)
    assert "_stop_words_id" not in vars(restored.vectorizer_)
    np.testing.assert_array_equal(restored.score(probe), reference)
    atomic_joblib_dump(second, restored)
    assert "_stop_words_id" not in vars(joblib.load(second).vectorizer_)
