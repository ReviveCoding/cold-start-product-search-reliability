from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


_TOKEN = re.compile(r"(?u)\b\w\w+\b")


@dataclass
class BM25Retriever:
    k1: float = 1.5
    b: float = 0.75

    def fit(self, products: pd.DataFrame) -> "BM25Retriever":
        self.category_history_ = {}
        self.history_cutoff_ = None
        self.product_ids_ = products.product_id.to_numpy()
        text = products["title"].fillna("").astype(str).tolist()
        self.vectorizer_ = CountVectorizer(token_pattern=_TOKEN.pattern, lowercase=True)
        counts = self.vectorizer_.fit_transform(text).astype(np.float64).tocsr()
        self.doc_len_ = np.asarray(counts.sum(axis=1)).ravel()
        self.avgdl_ = float(max(self.doc_len_.mean(), 1e-9))
        n_docs = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf_ = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        self.counts_ = counts
        return self

    def fit_category_history(
        self, products: pd.DataFrame, queries: pd.DataFrame, interactions: pd.DataFrame, *, cutoff: int
    ) -> None:
        """Collect normalized query category votes from earlier clicks only."""
        text = queries.set_index("query_id")["query"].astype(str)
        lookup = text.str.casefold().str.split().str.join(" ")
        catalog = products.set_index("product_id")
        valid = interactions.time_block.lt(cutoff)
        past = interactions.loc[valid, ["query_id", "product_id", "time_block", "clicked"]].copy()
        past = past[past.product_id.map(catalog.launch_block).le(past.time_block)].copy()
        past["text"] = past.query_id.map(lookup)
        past["category"] = past.product_id.map(catalog.category)
        clicked = past.loc[past.clicked.eq(1)]
        votes = clicked.groupby(["text", "category"], sort=True, observed=True).agg(
            clicks=("product_id", "size"), items=("product_id", "nunique"),
            blocks=("time_block", "nunique"),
        )
        total = votes.clicks.groupby(level=0).transform("sum")
        # Repeated clicks can be sparse. Accept a unique plurality only
        # when the same category also dominates the prior impression mix.
        counts = past.groupby(["text", "category"], observed=True).size()
        best = counts.groupby(level=0).rank(method="min", ascending=False)
        other = counts.where(best > 1, 0).groupby(level=0).transform("max")
        dominant = (counts.groupby(level=0).rank(ascending=False) == 1) & (counts >= 1.25 * other)
        leader = votes.clicks.groupby(level=0).rank(ascending=False).eq(1)
        supported = (3 * votes.clicks >= 2 * total) | dominant.reindex(votes.index)
        strong = leader & supported & votes["items"].ge(2) & votes.blocks.ge(2)
        self.category_history_ = {text: category for text, category in votes.index[strong] if text}
        self.history_cutoff_ = cutoff

    def score(self, query: str) -> np.ndarray:
        q = self.vectorizer_.transform([query])
        terms = q.indices
        if len(terms) == 0:
            return np.zeros(len(self.product_ids_), dtype=float)
        scores = np.zeros(len(self.product_ids_), dtype=float)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len_ / self.avgdl_)
        for term in terms:
            tf = self.counts_[:, term].toarray().ravel()
            scores += self.idf_[term] * ((tf * (self.k1 + 1)) / (tf + norm + 1e-12))
        return scores

    def search(self, query: str, k: int = 20) -> pd.DataFrame:
        scores = self.score(query)
        order = np.argsort(-scores)[:k]
        return pd.DataFrame({"product_id": self.product_ids_[order], "bm25_score": scores[order]})
