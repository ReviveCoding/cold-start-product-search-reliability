"""Replay new synthetic future blocks with one frozen, locally trained model."""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd


def replay(config, future_seeds: list[int]) -> pd.DataFrame:
    """Compare original and new logs without changing any release artifact."""
    from product_search.data.synthetic import generate_synthetic_bundle
    from product_search.evaluation.metrics import prediction_metrics
    from product_search.features import build_temporal_product_behavior_reference
    from product_search.pipeline import _add_strict_temporal_retrieval_context
    from product_search.ranking.context import with_rank_context
    from product_search.ranking.lambdamart import LambdaMARTRanker

    if config.data_source != "synthetic":
        raise ValueError("Future-block replication requires the synthetic generator")
    if len(set(future_seeds)) != len(future_seeds) or any(s <= 0 for s in future_seeds):
        raise ValueError("Provide distinct positive future seeds")
    out = config.output_dir
    model = joblib.load(out / "behavior_model.joblib")
    transfer = joblib.load(out / "qrsbt.joblib")
    ranker = LambdaMARTRanker.load(out / "lambdamart_model.json", out / "lambdamart_metadata.json")
    baseline = pd.read_csv(out / "behavior_future_audit_features.csv", float_precision="round_trip")
    logged = pd.read_csv(out / "data" / "interactions.csv", float_precision="round_trip")
    final = int(logged.time_block.max())
    rows = []
    for seed in [None, *future_seeds]:
        data = generate_synthetic_bundle(
            seed=config.seed, future_seed=seed, **config.raw["synthetic"]
        )
        prefix = data.interactions.loc[data.interactions.time_block.lt(final)]
        pd.testing.assert_frame_equal(
            prefix, logged.loc[logged.time_block.lt(final)], check_exact=True
        )
        products = data.products.loc[data.products.launch_block.lt(final)].reset_index(drop=True)
        reference = build_temporal_product_behavior_reference(
            prefix, products, time_blocks=[final]
        )
        events = data.interactions.loc[
            data.interactions.time_block.eq(final)
            & data.interactions.product_id.isin(products.product_id)
        ].sort_values(["query_id", "position", "product_id"], kind="stable")
        observed = events.merge(reference, on=["time_block", "product_id"], validate="many_to_one")
        frames, anchors = _add_strict_temporal_retrieval_context(
            {"future": observed}, queries=data.queries, products=products,
            retrieval_config=config.raw["retrieval"], seed=config.seed,
        )
        context = data.queries[["query_id", "intent", "category"]].rename(
            columns={"intent": "query_intent", "category": "query_category"}
        )
        frame = frames["future"].merge(context, on="query_id", validate="many_to_one")
        frame = frame.merge(anchors, on=["time_block", "query_id"], validate="many_to_one")
        frame = transfer.transfer(frame, behavior_reference=reference)
        frame = with_rank_context(frame, products)
        frame["semantic_rank_score"] = ranker.predict(frame)
        frame["behavior_score"] = model.predict_proba(frame)[:, 1]
        frame["preference"] = model.preference(frame)[:, 1]
        if seed is None:
            pd.testing.assert_frame_equal(logged, data.interactions, check_exact=True)
            for col in ("query_id", "product_id", "clicked", "position"):
                np.testing.assert_array_equal(frame[col], baseline[col])
            np.testing.assert_allclose(
                frame.behavior_score, baseline.behavior_score, rtol=0, atol=1e-12
            )
        metrics = prediction_metrics(frame)
        rows.append({
            "catalog": config.seed, "future_seed": seed if seed is not None else "original",
            "rows": len(frame), "clicks": int(frame.clicked.sum()), **metrics,
            "preference_brier": prediction_metrics(frame, "preference")["brier"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    from _bootstrap import bootstrap_src

    bootstrap_src()
    from product_search.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Config for trusted local model artifacts")
    parser.add_argument("--future-seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    rows = replay(load_config(args.config), args.future_seeds)
    # A single-class future block has no defined ROC AUC.
    print(rows.to_json(orient="records", indent=2, double_precision=15))


if __name__ == "__main__":
    main()
