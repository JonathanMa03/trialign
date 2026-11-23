"""Okapi BM25 lexical scores with explicit query/document roles."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

VERSION = "bm25-okapi-1"


class BM25Encoder:
    name = "bm25"

    def __init__(self, *, k1=1.5, b=0.75):
        if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and b between 0 and 1.")
        self.k1, self.b = float(k1), float(b)
        self.vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")

    def fit(self, texts):
        counts = self.vectorizer.fit_transform(list(texts)).astype(np.float64).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        avg = float(lengths.mean())
        if avg <= 0:
            raise ValueError("BM25 needs nonempty tokenized documents.")
        n = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        weights = counts.copy()
        row_index = np.repeat(np.arange(n), np.diff(weights.indptr))
        denominator = weights.data + self.k1 * (1 - self.b + self.b * lengths[row_index] / avg)
        weights.data = self.idf[weights.indices] * weights.data * (self.k1 + 1) / denominator
        self.document_weights = weights
        self.average_length = avg
        return self

    def scores(self, queries):
        """Raw BM25 against the fitted documents; query terms count once."""
        query = self.vectorizer.transform(list(queries)).astype(np.float64)
        query.data[:] = 1
        return (query @ self.document_weights.T).toarray()

    def pair_scores(self, texts, left_count):
        forward = self.scores(texts[:left_count])[:, left_count:]
        reverse = self.scores(texts[left_count:])[:, :left_count]
        return (forward + reverse.T) / 2

    def encode(self, texts):
        """Normalized BM25-weighted document features for visualization only."""
        counts = self.vectorizer.transform(list(texts)).astype(np.float64).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        rows = np.repeat(np.arange(len(lengths)), np.diff(counts.indptr))
        denominator = counts.data + self.k1 * (
            1 - self.b + self.b * lengths[rows] / self.average_length
        )
        counts.data = self.idf[counts.indices] * counts.data * (self.k1 + 1) / denominator
        return sparse.csr_matrix(normalize(counts, norm="l2"))
