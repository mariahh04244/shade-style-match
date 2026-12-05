"""The search engine: lexical, semantic and hybrid retrieval plus tag-aware reranking.

Methods
-------
bm25         lexical baseline
tfidf        vector-space cosine baseline
lsa          latent semantic (SVD) retrieval, no extra dependencies
dense        sentence-embedding retrieval (needs sentence-transformers; optional)
hybrid_lsa   reciprocal-rank fusion of bm25 + lsa
hybrid_dense reciprocal-rank fusion of bm25 + dense
hybrid       hybrid_dense when dense is available, otherwise hybrid_lsa

Any method can be followed by tag reranking (``use_tags=True``): the top candidates
are re-scored as  score/max_score + tag_weight * tag_match(query, doc),  where
``tag_match`` rewards documents whose hair type, skin depth, undertone, needs, style
and shade-fit tags agree with the tags parsed from the query.  It reorders the
candidate pool; it never adds documents the base method did not retrieve.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .extract import Tags, extract_tags, matched_labels, tag_match
from .indexes import (
    BM25,
    LSA,
    DenseRetriever,
    SentenceTransformerEncoder,
    TermMatrix,
    TfidfVSM,
    sentence_transformers_installed,
)
from .preprocess import make_analyzer


@dataclass
class Doc:
    id: str
    text: str
    title: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)
    tags: Tags = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass
class Hit:
    rank: int
    doc: Doc
    score: float
    tag_match: float = 0.0
    matched: Dict[str, list] = field(default_factory=dict)


def top_indices(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n largest scores, ties broken by lower index (deterministic)."""
    n = min(n, len(scores))
    if n <= 0:
        return np.array([], dtype=np.int64)
    part = np.argpartition(-scores, n - 1)[:n] if n < len(scores) else np.arange(len(scores))
    return part[np.lexsort((part, -scores[part]))]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60, weights: Optional[Sequence[float]] = None) -> Dict[int, float]:
    """RRF: score(d) = sum_i w_i / (k + rank_i(d)), ranks starting at 1."""
    weights = weights or [1.0] * len(rankings)
    fused: Dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, idx in enumerate(ranking, start=1):
            fused[int(idx)] += w / (k + rank)
    return fused


BASE_METHODS = ("bm25", "tfidf", "lsa", "dense")
ALL_METHODS = BASE_METHODS + ("hybrid_lsa", "hybrid_dense", "hybrid")


class SearchEngine:
    def __init__(
        self,
        docs: Sequence[Doc],
        *,
        stem: bool = True,
        lsa_dims: int = 100,
        dense="auto",
        dense_cache: Optional[str] = None,
        k1: float = 1.2,
        b: float = 0.75,
        rrf_k: int = 60,
        tag_weight: float = 0.5,
        candidate_depth: int = 100,
    ):
        """``dense`` is "auto" (use sentence-transformers if installed), "off", or a
        callable mapping list[str] -> (n, d) array (used by the tests)."""
        self.docs: List[Doc] = list(docs)
        self.rrf_k, self.tag_weight, self.candidate_depth = rrf_k, tag_weight, candidate_depth
        self.analyze = make_analyzer(use_stem=stem, use_stop=True)

        for d in self.docs:
            if not d.tags:
                d.tags = extract_tags(d.full_text, d.meta)

        tokenized = [self.analyze(d.full_text) for d in self.docs]
        self.tm = TermMatrix(tokenized)
        self.bm25 = BM25(self.tm, k1=k1, b=b)
        self.tfidf = TfidfVSM(self.tm)
        try:
            self.lsa: Optional[LSA] = LSA(self.tfidf, dims=lsa_dims)
        except ValueError:
            self.lsa = None

        self.dense: Optional[DenseRetriever] = None
        self.dense_note = ""
        texts = [d.full_text for d in self.docs]
        if dense == "off":
            self.dense_note = "dense retrieval disabled"
        elif callable(dense):
            self.dense = DenseRetriever(texts, dense, dense_cache)
        elif sentence_transformers_installed():
            self.dense = DenseRetriever(texts, SentenceTransformerEncoder(), dense_cache)
        else:
            self.dense_note = "sentence-transformers not installed; dense/hybrid_dense unavailable (hybrid uses LSA)"

    # ------------------------------------------------------------------ helpers
    @property
    def methods(self) -> List[str]:
        out = ["bm25", "tfidf"]
        if self.lsa:
            out += ["lsa", "hybrid_lsa"]
        if self.dense:
            out += ["dense", "hybrid_dense"]
        out.append("hybrid")
        return out

    def _ranked(self, method: str, query: str, tokens: List[str], depth: int):
        """Return (indices, scores) of the top ``depth`` documents for a base or hybrid method."""
        if method == "hybrid":
            method = "hybrid_dense" if self.dense else "hybrid_lsa"
        if method in ("hybrid_lsa", "hybrid_dense"):
            sem = "lsa" if method == "hybrid_lsa" else "dense"
            lists = [self._ranked("bm25", query, tokens, depth)[0], self._ranked(sem, query, tokens, depth)[0]]
            fused = reciprocal_rank_fusion(lists, k=self.rrf_k)
            idx = np.array(sorted(fused, key=lambda i: (-fused[i], i)), dtype=np.int64)[:depth]
            return idx, np.array([fused[i] for i in idx])
        if method == "bm25":
            scores = self.bm25.scores(tokens)
        elif method == "tfidf":
            scores = self.tfidf.scores(tokens)
        elif method == "lsa":
            if not self.lsa:
                raise ValueError("LSA unavailable (corpus too small)")
            scores = self.lsa.scores(tokens)
        elif method == "dense":
            if not self.dense:
                raise ValueError(f"dense unavailable: {self.dense_note}")
            scores = self.dense.scores(query)
        else:
            raise ValueError(f"unknown method {method!r}; choose from {ALL_METHODS}")
        idx = top_indices(scores, depth)
        if method in ("bm25", "tfidf", "lsa"):
            idx = idx[scores[idx] > 1e-12]  # zero overlap is not a match
        return idx, scores[idx]

    # ------------------------------------------------------------------- search
    def query_tags(self, query: str) -> Tags:
        return extract_tags(query)

    def search(self, query: str, method: str = "hybrid", k: int = 10, use_tags: bool = False, tag_weight: Optional[float] = None) -> List[Hit]:
        tokens = self.analyze(query)
        depth = max(k, self.candidate_depth) if use_tags else k
        idx, scores = self._ranked(method, query, tokens, depth)
        qtags = extract_tags(query)
        w = self.tag_weight if tag_weight is None else tag_weight

        matches = [tag_match(qtags, self.docs[i].tags) for i in idx]
        if use_tags and qtags and len(idx):
            top = float(scores.max()) or 1.0
            final = scores / top + w * np.asarray(matches)
            order = np.lexsort((np.arange(len(idx)), -final))
            idx, scores, matches = idx[order], final[order], [matches[j] for j in order]
        hits = []
        for rank, (i, s, m) in enumerate(zip(idx[:k], scores[:k], matches[:k]), start=1):
            doc = self.docs[int(i)]
            hits.append(Hit(rank=rank, doc=doc, score=float(s), tag_match=float(m), matched=matched_labels(qtags, doc.tags)))
        return hits

    def ranked_ids(self, query: str, method: str, k: int = 10, use_tags: bool = False, tag_weight: Optional[float] = None) -> List[str]:
        return [h.doc.id for h in self.search(query, method, k, use_tags, tag_weight)]
