import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from product_search.ranking.lambdamart import LambdaMARTRanker


@pytest.mark.parametrize(("profile", "rate"), [("full-v2", 1.0), ("legacy-v1", 0.9)])
def test_lambdamart_native_model_roundtrip(tmp_path: Path, profile: str, rate: float):
    frame = pd.DataFrame(
        {
            "query_id": [0, 0, 0, 1, 1, 1],
            "product_id": [0, 1, 2, 0, 1, 2],
            "feature": [0.9, 0.4, 0.1, 0.2, 0.8, 0.3],
            "relevance": [3, 1, 0, 0, 3, 1],
        }
    )
    ranker = LambdaMARTRanker(n_estimators=4, seed=7, sampling_profile=profile).fit(
        frame, ["feature"], label="relevance"
    )
    params = ranker.model_.get_params()
    assert params["subsample"] == params["colsample_bytree"] == rate
    expected = ranker.predict(frame)
    model_path = tmp_path / "ranker.json"
    metadata_path = tmp_path / "ranker_metadata.json"
    ranker.save(model_path, metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["sampling_profile"] == profile
    assert metadata["subsample"] == metadata["colsample_bytree"] == rate
    restored = LambdaMARTRanker.load(model_path, metadata_path)
    actual = restored.predict(frame)
    assert restored.features_ == ["feature"]
    assert restored.sampling_profile == profile
    assert restored.group_columns_ == ["query_id"]
    assert np.allclose(actual, expected)
    if profile == "legacy-v1":
        for key in ("sampling_profile", "subsample", "colsample_bytree", "group_columns"):
            del metadata[key]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        archived = LambdaMARTRanker.load(model_path, metadata_path)
        assert archived.sampling_profile == "legacy-v1"
        np.testing.assert_allclose(archived.predict(frame), expected)
    metadata["subsample"] = 0.5
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sampling metadata"):
        LambdaMARTRanker.load(model_path, metadata_path)


def test_ranker_compares_only_items_in_the_same_slate(monkeypatch):
    from product_search.ranking import lambdamart

    captured = []

    class Capture:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y, *, group, verbose):
            captured.append((x["marker"].tolist(), y.tolist(), group.tolist()))

    monkeypatch.setattr(lambdamart, "XGBRanker", Capture)
    frame = pd.DataFrame(
        {
            "query_id": [1, 0, 0, 0, 1, 0, 0],
            "time_block": [1, 1, 0, 0, 1, 1, 1],
            "product_id": [4, 2, 2, 1, 1, 1, 3],
            "marker": [14, 12, 2, 1, 11, 10, 13],
            "relevance": [3, 0, 1, 2, 1, 2, 3],
        }
    )
    for data in (frame, frame.iloc[::-1]):
        fitted = LambdaMARTRanker().fit(data, ["marker"])
        assert fitted.group_columns_ == ["query_id", "time_block"]
        assert captured[-1] == ([1, 2, 10, 12, 13, 11, 14], [2, 1, 2, 0, 3, 1, 3], [2, 3, 2])
    LambdaMARTRanker(sampling_profile="legacy-v1").fit(frame, ["marker"])
    assert captured[-1][-1] == [5, 2]
    with pytest.raises(ValueError, match="group identifier"):
        LambdaMARTRanker().fit(frame.assign(time_block=np.nan), ["marker"])
