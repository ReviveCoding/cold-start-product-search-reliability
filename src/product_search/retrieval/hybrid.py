from __future__ import annotations

import numpy as np
import pandas as pd

from ..ranking.context import _tokens


def _percentile(values: np.ndarray) -> np.ndarray:
    """Deterministic percentile ranks with average ties."""
    return pd.Series(np.asarray(values, dtype=float)).rank(method="average", pct=True).to_numpy()


def validate_hybrid_settings(candidate_k, lexical_weight, dense_weight):
    if candidate_k < 1:
        raise ValueError("candidate_k must be positive")
    if lexical_weight < 0 or dense_weight < 0 or lexical_weight + dense_weight <= 0:
        raise ValueError("hybrid weights must be nonnegative with a positive sum")


def hybrid_retrieve(
    query: str,
    *,
    products: pd.DataFrame,
    bm25,
    dense,
    candidate_k: int,
    cutoff_block: int | None = None,
    lexical_weight: float = 0.45,
    dense_weight: float = 0.55,
    catalog_expansion: bool = False,
    category_depth: int = 10,
) -> pd.DataFrame:
    """Retrieve lexical and dense candidates, optionally extending the original list.

    The function is shared by offline candidate generation, query-anchor construction, and serving,
    preventing silent differences in availability filters, tie-breaking, or score normalization.
    """
    validate_hybrid_settings(candidate_k, lexical_weight, dense_weight)
    lexical = bm25.score(query)
    semantic = dense.score(query)
    primary = hybrid_from_scores(
        products, bm25.product_ids_, lexical, dense.product_ids_, semantic,
        candidate_k, cutoff_block=cutoff_block, lexical_weight=lexical_weight, dense_weight=dense_weight,
    )
    if not catalog_expansion or primary.empty:
        return primary
    history = {}
    attributes = {}
    if cutoff_block is not None and getattr(bm25, "history_cutoff_", None) == cutoff_block:
        history = bm25.category_history_
        attributes = getattr(bm25, "attribute_history_", {})
    key = " ".join(query.casefold().split())
    return _expand_catalog(
        query, products, primary, candidate_k, cutoff_block,
        dict(zip(map(int, bm25.product_ids_), lexical, strict=True)),
        dict(zip(map(int, dense.product_ids_), semantic, strict=True)),
        history.get(key), category_depth, attributes.get(key),
    )


def _expand_catalog(
    query: str,
    products: pd.DataFrame,
    primary: pd.DataFrame,
    limit: int,
    cutoff: int | None,
    lexical: dict[int, float],
    semantic: dict[int, float],
    history_category: str | None = None,
    category_depth: int = 10,
    history_attribute: str | None = None,
) -> pd.DataFrame:
    """Append catalog matches while preserving hybrid scores and prefix order."""
    fields = ["category", "attribute", "brand", "model"]
    tokens = _tokens(query)
    if not tokens or not set(fields).issubset(products):
        return primary
    available = products if cutoff is None else products[products.launch_block.astype(int) <= cutoff]
    # Resolve model names only after filtering. A future listing must never supply a
    # category hint or make a presently unique reference ambiguous.
    catalog = {
        int(pid): tuple(map(_tokens, values))
        for pid, *values in available[["product_id", *fields]].itertuples(index=False, name=None)
    }
    resolved = [
        (category, attribute)
        for category, attribute, brand, model in catalog.values()
        if brand and model and brand <= tokens and model <= tokens
    ]
    category_hint, attribute_hint = resolved[0] if len(resolved) == 1 else (None, None)
    historical = _tokens(history_category)
    # A model code can span several categories or refer to an item that
    # has yet to launch. Preserve explicit categories and exact matches.
    explicit = {cat for cat, *_ in catalog.values() if cat and cat <= tokens}
    use_history = bool(historical) and (not explicit or len(explicit) > 1 and historical in explicit)
    if use_history:
        depth = sum(catalog[pid][0] == historical for pid in primary.product_id)
        conflict = catalog[primary.iloc[0].product_id][0] != historical
        use_history = conflict or depth < category_depth or len(explicit) > 1
    if use_history:
        if historical != category_hint:
            attribute_hint = None
        category_hint = historical
    seen = set(primary.product_id)
    extra = []
    for pid, (category, attribute, brand, model) in catalog.items():
        if pid in seen or not category or not (category <= tokens or category == category_hint):
            continue
        if pid not in lexical or pid not in semantic:
            continue
        attr_match = bool(attribute) and (
            attribute <= tokens or (category == category_hint and attribute == attribute_hint)
        )
        model_match = bool(model) and model <= tokens
        brand_match = bool(brand) and brand <= tokens
        extra.append((not attr_match, not model_match, not brand_match, -lexical[pid], -semantic[pid], pid))
    if use_history:
        # Resolve the anchor independently of the original retrieval scores.
        selected = [*primary.product_id, *(row[-1] for row in sorted(extra)[:limit])]
        peers = [pid for pid in selected if catalog[pid][0] == historical]
        if peers:
            exact = [
                pid for pid in peers
                if all(field and field <= tokens for field in catalog[pid][2:])
            ]
            prior = _tokens(history_attribute)
            supported = [
                pid for pid in peers
                if not resolved and not explicit and prior and catalog[pid][1] == prior
            ]
            anchor = (exact or supported or peers)[0]
            primary = primary.assign(query_anchor_product_id=anchor)
    if not extra:
        return primary
    ids = [row[-1] for row in sorted(extra)[:limit]]
    # Preserve the original order even when a consumer sorts by retrieval score.
    tail = pd.DataFrame({
        "product_id": ids,
        "bm25_score": [float(lexical[pid]) for pid in ids],
        "dense_score": [float(semantic[pid]) for pid in ids],
        "candidate_source": "catalog",
        "retrieval_score": primary.retrieval_score.min() * np.arange(len(ids), 0, -1) / (len(ids) + 1),
    })
    if "query_anchor_product_id" in primary:
        tail["query_anchor_product_id"] = primary.iloc[0].query_anchor_product_id
    return pd.concat([primary, tail], ignore_index=True)


def hybrid_from_scores(
    products, bm25_ids, lexical_scores, dense_ids, dense_scores, candidate_k,
    *, cutoff_block=None, lexical_weight=0.45, dense_weight=0.55,
) -> pd.DataFrame:
    validate_hybrid_settings(candidate_k, lexical_weight, dense_weight)
    lexical_scores = np.asarray(lexical_scores, dtype=float)
    dense_scores = np.asarray(dense_scores, dtype=float)
    bm25_ids = np.asarray(bm25_ids, dtype=int)
    dense_ids = np.asarray(dense_ids, dtype=int)
    if lexical_scores.shape[0] != bm25_ids.shape[0]:
        raise RuntimeError("BM25 score and product-ID lengths differ")
    if dense_scores.shape[0] != dense_ids.shape[0]:
        raise RuntimeError("Dense score and product-ID lengths differ")

    if cutoff_block is None:
        available_ids = set(products.product_id.astype(int))
    else:
        available_ids = set(
            products.loc[
                products.launch_block.astype(int) <= int(cutoff_block), "product_id"
            ].astype(int)
        )
    if not available_ids:
        return pd.DataFrame(
            columns=[
                "product_id",
                "bm25_score",
                "dense_score",
                "candidate_source",
                "retrieval_score",
            ]
        )

    lexical_available = np.fromiter(
        (int(pid) in available_ids for pid in bm25_ids), dtype=bool, count=len(bm25_ids)
    )
    dense_available = np.fromiter(
        (int(pid) in available_ids for pid in dense_ids), dtype=bool, count=len(dense_ids)
    )

    lexical_order = np.argsort(
        np.where(lexical_available, -lexical_scores, np.inf), kind="stable"
    )[:candidate_k]
    dense_order = np.argsort(
        np.where(dense_available, -dense_scores, np.inf), kind="stable"
    )[:candidate_k]
    lexical_top = [int(bm25_ids[pos]) for pos in lexical_order if lexical_available[pos]]
    dense_top = [int(dense_ids[pos]) for pos in dense_order if dense_available[pos]]
    product_ids = list(dict.fromkeys([*lexical_top, *dense_top]))
    if not product_ids:
        return pd.DataFrame(
            columns=[
                "product_id",
                "bm25_score",
                "dense_score",
                "candidate_source",
                "retrieval_score",
            ]
        )

    lexical_map = {int(pid): float(score) for pid, score in zip(bm25_ids, lexical_scores, strict=True)}
    dense_map = {int(pid): float(score) for pid, score in zip(dense_ids, dense_scores, strict=True)}
    lexical_set, dense_set = set(lexical_top), set(dense_top)
    frame = pd.DataFrame(
        {
            "product_id": product_ids,
            "bm25_score": [lexical_map.get(pid, 0.0) for pid in product_ids],
            "dense_score": [dense_map.get(pid, 0.0) for pid in product_ids],
        }
    )
    frame["candidate_source"] = [
        "hybrid"
        if pid in lexical_set and pid in dense_set
        else ("bm25" if pid in lexical_set else "dense")
        for pid in product_ids
    ]
    total_weight = lexical_weight + dense_weight
    frame["retrieval_score"] = (
        lexical_weight * _percentile(frame.bm25_score.to_numpy())
        + dense_weight * _percentile(frame.dense_score.to_numpy())
    ) / total_weight
    return frame.sort_values(
        ["retrieval_score", "product_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)


def build_query_anchor_map(
    queries: pd.DataFrame,
    *,
    products: pd.DataFrame,
    bm25,
    dense,
    candidate_k: int,
    cutoff_block: int | None = None,
) -> dict[int, int]:
    """Build observable query anchors from the same hybrid retriever used online."""
    anchors: dict[int, int] = {}
    for row in queries.itertuples(index=False):
        candidates = hybrid_retrieve(
            str(row.query),
            products=products,
            bm25=bm25,
            dense=dense,
            candidate_k=candidate_k,
            cutoff_block=cutoff_block,
        )
        if candidates.empty:
            raise RuntimeError(f"No available anchor candidate for query_id={int(row.query_id)}")
        anchors[int(row.query_id)] = int(candidates.iloc[0].product_id)
    return anchors


def build_temporal_query_anchor_frame(
    queries: pd.DataFrame,
    *,
    products: pd.DataFrame,
    bm25,
    dense,
    candidate_k: int,
    time_blocks: list[int] | np.ndarray,
) -> pd.DataFrame:
    """Build availability-safe query anchors for every requested scoring block.

    Historical feature rows must not reuse a later release-time anchor because a product that did
    not yet exist could otherwise change relation features for earlier observations.  The returned
    table is keyed by ``(time_block, query_id)`` and can be merged directly into temporal frames.
    """
    blocks = sorted({int(block) for block in time_blocks})
    if not blocks:
        raise ValueError("time_blocks must contain at least one cutoff")
    rows: list[dict[str, int]] = []
    for block in blocks:
        anchors = build_query_anchor_map(
            queries,
            products=products,
            bm25=bm25,
            dense=dense,
            candidate_k=candidate_k,
            cutoff_block=block,
        )
        rows.extend(
            {
                "time_block": block,
                "query_id": int(query_id),
                "query_anchor_product_id": int(product_id),
            }
            for query_id, product_id in anchors.items()
        )
    result = pd.DataFrame(rows)
    if result.duplicated(["time_block", "query_id"]).any():
        raise RuntimeError("Temporal query-anchor frame contains duplicate keys")
    return result
