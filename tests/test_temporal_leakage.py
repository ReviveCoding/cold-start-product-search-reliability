import pandas as pd

from product_search.features import (
    BEHAVIOR_COLUMNS,
    build_product_behavior_snapshot,
    build_temporal_behavior_features,
    build_temporal_product_behavior_reference,
)


def test_same_block_events_see_identical_prior_state():
    products = pd.DataFrame({"product_id": [1], "launch_block": [0]})
    interactions = pd.DataFrame(
        {
            "time_block": [0, 0, 1],
            "user_id": [1, 2, 3],
            "query_id": [10, 11, 10],
            "product_id": [1, 1, 1],
            "position": [1, 1, 1],
            "impressed": [1, 1, 1],
            "clicked": [1, 0, 0],
            "purchased": [0, 0, 0],
            "logging_propensity": [0.5, 0.5, 0.5],
        }
    )
    features = build_temporal_behavior_features(interactions, products)
    block_zero = features[features.time_block == 0]
    assert block_zero.prior_impressions.eq(0).all()
    assert block_zero.prior_clicks.eq(0).all()
    next_block = features[features.time_block == 1].iloc[0]
    assert next_block.prior_impressions == 2
    assert next_block.prior_clicks == 1


def test_velocity_agrees_across_logged_reference_and_serving_cutoffs():
    products = pd.DataFrame({"product_id": [1, 2], "launch_block": [0, 0]})
    # The first two impressions arrive out of order. The product has no events
    # in blocks 1 or 2. Block 3 and later clicks must not affect its features at 3.
    events = pd.DataFrame(
        {
            "time_block": [0, 0, 3, 3, 4],
            "query_id": [11, 10, 12, 13, 11],
            "position": [1, 1, 1, 1, 1],
            "product_id": [1] * 5,
            "user_id": [1] * 5,
            "impressed": [1] * 5,
            "clicked": [0, 1, 1, 0, 1],
            "purchased": [0] * 5,
            "logging_propensity": [0.5] * 5,
        }
    )
    logged = build_temporal_behavior_features(events, products)
    reference = build_temporal_product_behavior_reference(events, products, time_blocks=[0, 3, 4])
    for cutoff, expected in [(0, 0.0), (3, 0.75), (4, (0.75**2 + 1) * 0.75)]:
        snapshot = build_product_behavior_snapshot(events, products, cutoff_block=cutoff)
        prior = reference.loc[reference.time_block == cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(snapshot[BEHAVIOR_COLUMNS], prior[BEHAVIOR_COLUMNS])
        assert snapshot.behavior_velocity.tolist() == [expected, 0.0]
        observed = logged.loc[logged.time_block == cutoff, BEHAVIOR_COLUMNS]
        assert observed.eq(snapshot.loc[0, BEHAVIOR_COLUMNS], axis="columns").all().all()

    compact = events.loc[events.time_block < 3].sort_values("query_id")
    compact = compact.drop(columns=["query_id", "position"])
    snapshot = build_product_behavior_snapshot(compact, products, cutoff_block=3)
    assert snapshot.behavior_velocity.tolist() == [0.75, 0.0]
    replay = build_temporal_product_behavior_reference(compact, products, time_blocks=[3])
    pd.testing.assert_frame_equal(replay[BEHAVIOR_COLUMNS], snapshot[BEHAVIOR_COLUMNS])
