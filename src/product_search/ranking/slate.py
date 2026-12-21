"""Pre-display response from observable slate context and historical behavior."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


SLATE_FEATURES = [
    "qrsbt_compatibility", "qrsbt_irrelevant_probability", "qrsbt_relevance_probability",
    "query_model_match", "query_brand_match", "query_category_match", "quality",
    "zero_history", "first_observed_age", "smoothed_ctr", "semantic_rank_score",
]


def slate_features(frame: pd.DataFrame) -> np.ndarray:
    """Evaluate complete (time_block, query_id) slates, invariant to input order."""
    # Grouping keys are never exported as numeric model inputs.
    key = [frame.time_block, frame.query_id]
    if any(column.isna().any() for column in key):
        raise ValueError("Slate keys must be present")

    groups = frame.groupby(["time_block", "query_id"], sort=False).ngroup()

    def visibility(score: pd.Series) -> pd.Series:
        rank = score.groupby(groups, sort=False).rank(method="average", ascending=False)
        return -np.log(np.log2(1.5 + rank))

    compatible = frame.qrsbt_compatibility.clip(0, 1)
    related = (1 - frame.qrsbt_irrelevant_probability).clip(0, 1)
    # Invert Q-RSBT utility = exact + .85 * substitute + .08 * complement.
    exact = (
        (frame.qrsbt_relevance_probability - 0.85 * compatible - 0.08 * (related - compatible))
        / 0.15
    ).clip(0, compatible)
    model = frame.query_model_match * frame.query_brand_match
    no_category = 1 - frame.query_category_match.groupby(groups, sort=False).transform("max")
    quality = frame.quality
    tier = (related + compatible).round() + model + quality
    age = frame.first_observed_age
    return np.column_stack([
        related, compatible, quality, model, no_category, frame.zero_history,
        age / (age + 1), frame.query_brand_match,
        visibility(related + compatible + exact + quality),
        visibility(tier + 0.1 * np.log(frame.smoothed_ctr.clip(lower=1e-6))),
        visibility(tier), visibility(frame.semantic_rank_score),
    ])


class SlateResponse:
    """Fit past blocks and shrink later Platt updates according to validation support."""

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame, label: str = "clicked") -> "SlateResponse":
        if train.time_block.max() >= validation.time_block.min():
            raise ValueError("Non-overlapping chronological partitions required")
        self.features_ = list(SLATE_FEATURES)
        self.model_ = LogisticRegression(C=0.1, max_iter=1000, tol=1e-8)
        self.model_.fit(slate_features(train), train[label])
        self.weight_ = len(validation) / (len(train) + len(validation))
        self.platt_ = None
        if validation[label].nunique() >= 2:
            raw = self.model_.decision_function(slate_features(validation))
            self.platt_ = LogisticRegression(max_iter=1000, tol=1e-8)
            self.platt_.fit(raw[:, None], validation[label])
        return self

    def predict_uncalibrated(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(slate_features(frame))[:, 1]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.model_.decision_function(slate_features(frame))
        if self.platt_ is not None:
            mapped = self.platt_.decision_function(raw[:, None])
            raw = raw + self.weight_ * (mapped - raw)
        probability = expit(raw).clip(1e-6, 1 - 1e-6)
        return np.column_stack([1 - probability, probability])
