"""Two complementary retrievers, implemented from scratch with numpy.

* BM25 — lexical. Great at exact terms: names, codes, numbers.
* LSA  — "dense" semantic vectors from a truncated SVD of the TF-IDF matrix.
         Matches on co-occurring vocabulary, so it can find a chunk about
         "parental leave" for a question about "having a baby".

Both expose the same tiny interface: fit on a list of texts, then
`scores(query) -> np.ndarray` with one score per chunk.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its
    of on or our that the their there this to was we what when where which who why
    will with you your""".split()
)
TOKEN = re.compile(r"[a-z0-9]+")


SUFFIXES = ("ing", "ed", "es", "s")


def stem(token: str) -> str:
    """Deliberately light suffix stripping: buoys -> buoy, reporting/reported -> report.

    Far cruder than Porter, but it only needs to make query and document agree,
    and it never touches short words or numbers.
    """
    if token.isdigit():
        return token
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 (Robertson & Zaragoza), with the usual k1/b defaults."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25":
        docs = [tokenize(t) for t in texts]
        self.tf = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(docs) else 0.0
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        # The "+1" variant keeps IDF positive even for very common terms.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_len or 1.0))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            f = np.array([tf[term] for tf in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


class LSA:
    """Latent Semantic Analysis: TF-IDF -> truncated SVD -> cosine similarity."""

    def __init__(self, dims: int = 64):
        self.dims = dims

    def _tfidf(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for term, count in Counter(tokenize(text)).items():
                j = self.vocab.get(term)
                if j is not None:
                    m[i, j] = 1 + math.log(count)  # sublinear tf
        return m * self.idf

    def fit(self, texts: list[str]) -> "LSA":
        docs = [set(tokenize(t)) for t in texts]
        df = Counter(term for d in docs for term in d)
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in self.vocab])
        x = self._tfidf(texts)
        # x ≈ U Σ Vᵀ; documents live in U·Σ, queries are folded in through V.
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        k = min(self.dims, len(s))
        self.components = vt[:k]
        self.doc_vecs = _normalize(x @ self.components.T)
        return self

    def embed(self, text: str) -> np.ndarray:
        return _normalize(self._tfidf([text]) @ self.components.T)[0]

    def scores(self, query: str) -> np.ndarray:
        return self.doc_vecs @ self.embed(query)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def reciprocal_rank_fusion(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Merge rankings without having to calibrate their score scales (Cormack et al., 2009).

    Each retriever contributes 1 / (k + rank) for every chunk; a chunk ranked
    highly by either retriever rises to the top.
    """
    fused = np.zeros_like(score_lists[0], dtype=float)
    for scores in score_lists:
        ranks = np.empty(len(scores), dtype=int)
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        fused += 1.0 / (k + ranks)
    return fused
