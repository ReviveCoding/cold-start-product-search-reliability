from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRanker

from ..config import DEFAULT_XGB_SAMPLING_PROFILE, XGB_SAMPLING_RATES


@dataclass
class LambdaMARTRanker:
    n_estimators: int = 50
    seed: int = 42
    sampling_profile: str = DEFAULT_XGB_SAMPLING_PROFILE

    def _sampling_params(self) -> dict[str, float]:
        profile = self.sampling_profile
        if not isinstance(profile, str) or profile not in XGB_SAMPLING_RATES:
            raise ValueError("Unknown LambdaMART sampling profile")
        rate = XGB_SAMPLING_RATES[profile]
        return {"subsample": rate, "colsample_bytree": rate}

    def fit(self, frame: pd.DataFrame, features: list[str], label: str = "relevance") -> "LambdaMARTRanker":
        # Each logged slate restarts its positions against that block's catalog.
        # Never compare versions of the same product from different blocks.
        keys = ["query_id"]
        if "time_block" in frame and self.sampling_profile != "legacy-v1":
            keys.append("time_block")
        if frame[keys].isna().any().any():
            raise ValueError("Missing ranking group identifier")
        ordered = frame.sort_values([*keys, "product_id"], kind="mergesort")
        groups = ordered.groupby(keys, sort=False, observed=True).size().to_numpy()
        self.group_columns_ = keys
        self.features_ = features
        self.model_ = XGBRanker(
            objective="rank:ndcg",
            n_estimators=self.n_estimators,
            max_depth=4,
            learning_rate=0.08,
            **self._sampling_params(),
            random_state=self.seed,
            n_jobs=1,
            tree_method="hist",
        )
        self.model_.fit(ordered[features], ordered[label], group=groups, verbose=False)
        self.sampling_profile_ = self.sampling_profile
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(frame[self.features_])

    def save(self, model_path: str | Path, metadata_path: str | Path) -> None:
        """Persist the booster with XGBoost's stable model format.

        XGBoost guarantees backward compatibility for saved models, but not for Python memory
        snapshots.  Feature order and wrapper metadata are stored separately as plain JSON.
        """
        if self.sampling_profile != self.sampling_profile_:
            raise RuntimeError("Sampling profile changed after fit")
        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{model_path.name}.",
            suffix=model_path.suffix or ".json",
            dir=model_path.parent,
            delete=False,
        )
        handle.close()
        temp_model = Path(handle.name)
        try:
            self.model_.save_model(temp_model)
            os.replace(temp_model, model_path)
        finally:
            temp_model.unlink(missing_ok=True)
        payload = {
            "format": "xgboost-stable-model",
            "features": list(self.features_),
            "group_columns": list(self.group_columns_),
            "n_estimators": int(self.n_estimators),
            "seed": int(self.seed),
            "sampling_profile": self.sampling_profile,
            **self._sampling_params(),
        }
        temp_metadata = metadata_path.with_name(f".{metadata_path.name}.tmp")
        temp_metadata.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temp_metadata, metadata_path)

    @classmethod
    def load(
        cls, model_path: str | Path, metadata_path: str | Path
    ) -> "LambdaMARTRanker":
        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format") != "xgboost-stable-model":
            raise RuntimeError("Unsupported LambdaMART persistence format")
        instance = cls(
            n_estimators=int(metadata.get("n_estimators", 0)),
            seed=int(metadata.get("seed", 0)),
            sampling_profile=metadata.get("sampling_profile", "legacy-v1"),
        )
        # Before profiles were recorded, this wrapper used 0.9 for both rates.
        rates = instance._sampling_params()
        if {"sampling_profile", *rates}.intersection(metadata) and (
            "sampling_profile" not in metadata
            or any(
                isinstance(metadata.get(key), bool) or metadata.get(key) != value
                for key, value in rates.items()
            )
        ):
            raise RuntimeError("Inconsistent LambdaMART sampling metadata")
        keys = metadata.get("group_columns", ["query_id"])
        if keys not in (["query_id"], ["query_id", "time_block"]):
            raise RuntimeError("Invalid LambdaMART training group columns")
        instance.group_columns_ = keys
        instance.features_ = list(metadata["features"])
        instance.model_ = XGBRanker()
        instance.model_.load_model(model_path)
        instance.sampling_profile_ = instance.sampling_profile
        return instance
