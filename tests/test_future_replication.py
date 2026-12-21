import pandas as pd

from product_search.data.synthetic import generate_synthetic_bundle


def test_future_seed_changes_only_the_final_interactions():
    settings = dict(seed=17, n_products=80, n_queries=6, n_time_blocks=5)
    original = generate_synthetic_bundle(**settings)
    replay = generate_synthetic_bundle(**settings, future_seed=41)
    for key in ("products", "queries", "relevance"):
        pd.testing.assert_frame_equal(getattr(original, key), getattr(replay, key), check_exact=True)
    a, b = original.interactions, replay.interactions
    pd.testing.assert_frame_equal(a[a.time_block < 4], b[b.time_block < 4], check_exact=True)
    assert not a.equals(b)
    repeat = generate_synthetic_bundle(**settings, future_seed=41)
    pd.testing.assert_frame_equal(b, repeat.interactions, check_exact=True)
