"""Observable query and catalog agreements for the semantic ranker."""
from __future__ import annotations

import re

import pandas as pd


_FIELDS = ("category", "attribute", "brand", "model")
CONTEXT_FEATURES = [
    name for field in _FIELDS for name in (f"anchor_{field}", f"query_{field}_match")
]


def _tokens(value: object) -> frozenset[str]:
    if pd.isna(value):
        return frozenset()
    return frozenset(re.findall(r"[^\W_]+", str(value).casefold()))


def with_rank_context(frame: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Use only candidate and retrieval-anchor metadata available at the row's cutoff."""
    ids = frame["product_id"]
    anchors = frame["query_anchor_product_id"]
    wanted = pd.Index(pd.concat([ids, anchors], ignore_index=True).unique())
    catalog = products.set_index("product_id", verify_integrity=True)
    if wanted.hasnans or not wanted.isin(catalog.index).all():
        raise ValueError("Missing product or retrieval anchor in rank context")
    catalog = catalog.loc[wanted]
    for key in (ids, anchors):
        launch = key.map(catalog["launch_block"])
        if not launch.le(frame["time_block"]).fillna(False).all():
            raise ValueError("Product or retrieval anchor unavailable at rank cutoff")

    queries = frame["query_text"].map(_tokens).tolist()
    values = {}
    for field in _FIELDS:
        lookup = catalog[field].map(_tokens).to_dict()
        items = [lookup[pid] for pid in ids]
        values[f"anchor_{field}"] = [
            int(bool(tokens) and tokens == lookup[anchor])
            for tokens, anchor in zip(items, anchors, strict=True)
        ]
        values[f"query_{field}_match"] = [
            int(bool(tokens) and tokens <= query)
            for tokens, query in zip(items, queries, strict=True)
        ]
    return frame.assign(**values)
