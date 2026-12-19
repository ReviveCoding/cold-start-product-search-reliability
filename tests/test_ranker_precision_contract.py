"""Cross-platform LambdaMART candidate precision and legacy persistence contracts."""

import json

import numpy as np
import pandas as pd

from product_search.ranking.lambdamart import LambdaMARTRanker


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": [0, 0, 0, 1, 1, 1],
            "product_id": [1, 2, 3, 1, 2, 3],
            "dense_score": [0.755, 0.651, 0.602, 0.799, 0.652, 0.61],
            "relevance": [3, 2, 0, 3, 0, 1],
        }
    )


def test_new_ranker_quantization_ignores_sub_decimal_noise():
    frame = _frame()
    a = frame.copy()
    b = frame.copy()
    a["dense_score"] += 1e-14
    b["dense_score"] -= 1e-14
    ranker = LambdaMARTRanker(n_estimators=4, seed=42)
    ranker.features_ = ["dense_score"]
    pd.testing.assert_frame_equal(ranker._model_features(a), ranker._model_features(b))
    ranker.fit(frame, ["dense_score"], "relevance")
    np.testing.assert_array_equal(ranker.predict(a), ranker.predict(b))


def test_input_precision_persisted_and_old_manifest_remains_raw(tmp_path):
    ranker = LambdaMARTRanker(n_estimators=4, seed=42).fit(
        _frame(), ["dense_score"], "relevance"
    )
    model = tmp_path / "model.json"
    metadata = tmp_path / "model_metadata.json"
    ranker.save(model, metadata)
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert payload["input_round_decimals"] == 11
    loaded = LambdaMARTRanker.load(model, metadata)
    assert loaded.input_round_decimals == 11
    np.testing.assert_array_equal(loaded.predict(_frame()), ranker.predict(_frame()))

    payload.pop("input_round_decimals")
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    legacy = LambdaMARTRanker.load(model, metadata)
    assert legacy.input_round_decimals is None
