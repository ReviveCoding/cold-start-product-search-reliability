"""Platform-input precision and persistence regressions for XGBoost ranking."""

import json

import numpy as np
import pandas as pd

from product_search.ranking.lambdamart import (
    LambdaMARTRanker,
    _NUMERIC_FEATURE_DIGITS,
    _ranker_features,
)


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": [0, 0, 0, 1, 1, 1],
            "product_id": [10, 11, 12, 20, 21, 22],
            "dense_score": [0.9, 0.4, 0.1, 0.2, 0.8, 0.3],
            "price_log": [2.1, 3.0, 4.2, 1.9, 2.5, 3.6],
            "relevance": [3, 1, 0, 0, 3, 1],
        }
    )


def test_platform_rounding_rejects_machine_epsilon_input_jitter() -> None:
    original = _training_frame()
    perturbed = original.copy()
    perturbed["dense_score"] += 3e-15
    perturbed["price_log"] -= 2e-15
    features = ["dense_score", "price_log"]
    stable = _ranker_features(original, features, _NUMERIC_FEATURE_DIGITS)
    stable_perturbed = _ranker_features(perturbed, features, _NUMERIC_FEATURE_DIGITS)
    pd.testing.assert_frame_equal(stable, stable_perturbed, check_exact=True)
    assert stable.columns.tolist() == features


def test_ranker_predictions_stable_under_sub_precision_jitter(tmp_path) -> None:
    frame = _training_frame()
    ranker = LambdaMARTRanker(n_estimators=5, seed=42).fit(
        frame, ["dense_score", "price_log"]
    )
    perturbed = frame.copy()
    perturbed["dense_score"] += 3e-15
    np.testing.assert_array_equal(ranker.predict(frame), ranker.predict(perturbed))

    model_path = tmp_path / "model.json"
    meta_path = tmp_path / "metadata.json"
    ranker.save(model_path, meta_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["feature_precision_decimals"] == _NUMERIC_FEATURE_DIGITS
    reloaded = LambdaMARTRanker.load(model_path, meta_path)
    np.testing.assert_array_equal(ranker.predict(frame), reloaded.predict(perturbed))


def test_legacy_model_without_precision_metadata_remains_loadable(tmp_path) -> None:
    frame = _training_frame()
    ranker = LambdaMARTRanker(n_estimators=5, seed=42).fit(
        frame, ["dense_score", "price_log"]
    )
    model_path = tmp_path / "model.json"
    meta_path = tmp_path / "metadata.json"
    ranker.save(model_path, meta_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata.pop("feature_precision_decimals")
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    legacy = LambdaMARTRanker.load(model_path, meta_path)
    assert legacy.feature_precision_decimals_ is None
    assert legacy.features_ == ["dense_score", "price_log"]
