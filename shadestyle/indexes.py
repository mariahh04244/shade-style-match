"""Retrieval models: BM25, TF-IDF cosine, LSA (latent semantic), optional dense embeddings.

All models share one sparse term-frequency matrix (``TermMatrix``) so the corpus is
tokenised and counted once.

BM25 (Lucene-style, non-negative IDF), for query term t and document d:

    score(q, d) = sum_t  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

LSA is a truncated SVD of the TF-IDF matrix; queries are folded into the same
low-dimensional space, so "dry"/"brittle" or "ashy"/"chalky" can match without
sharing a word.  It is the dependency-free stand-in for neural embeddings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


class TermMatrix:
    """Document-term count matrix (CSR) plus vocabulary and document lengths."""

    def __init__(self, tokenized: Sequence[Sequence[str]]):
        vocab: Dict[str, int] = {}
        indptr, indices, data = [0], [], []
        for toks in tokenized:
            for term, c in Counter(toks).items():
                indices.append(vocab.setdefault(term, len(vocab)))
                data.append(c)
            indptr.append(len(indices))
        n = len(tokenized)
        self.vocab = vocab
        self.tf = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
            shape=(n, max(len(vocab), 1)),
        )
        self.n_docs = n
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel()
        self.df = np.diff(self.tf.tocsc().indptr).astype(np.float64)

    def query_counts(self, tokens: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Known query terms as (column indices, counts)."""
        counts = Counter(t for t in tokens if t in self.vocab)
        idx = np.fromiter((self.vocab[t] for t in counts), dtype=np.int64, count=len(counts))
        cnt = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
        return idx, cnt


class BM25:
    def __init__(self, tm: TermMatrix, k1: float = 1.2, b: float = 0.75):
        self.tm, self.k1, self.b = tm, k1, b
        n = tm.n_docs
        avgdl = float(tm.doc_len.mean()) if n else 1.0
        self.idf = np.log(1.0 + (n - tm.df + 0.5) / (tm.df + 0.5))
        coo = tm.tf.tocoo()
        denom = coo.data + k1 * (1.0 - b + b * tm.doc_len[coo.row] / (avgdl or 1.0))
        w = self.idf[coo.col] * coo.data * (k1 + 1.0) / denom
        self.W = sp.csc_matrix((w, (coo.row, coo.col)), shape=tm.tf.shape)

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        idx, cnt = self.tm.query_counts(tokens)
        if idx.size == 0:
            return np.zeros(self.tm.n_docs)
        return np.asarray(self.W[:, idx] @ cnt).ravel()


class TfidfVSM:
    """Vector-space model: sublinear tf x smoothed idf, cosine similarity."""

    def __init__(self, tm: TermMatrix):
        self.tm = tm
        self.idf = np.log((1.0 + tm.n_docs) / (1.0 + tm.df)) + 1.0
        tf = tm.tf.copy()
        tf.data = 1.0 + np.log(tf.data)
        self.X = normalize(tf @ sp.diags(self.idf), norm="l2", copy=False).tocsr()

    def qvec(self, tokens: Sequence[str]) -> sp.csr_matrix:
        idx, cnt = self.tm.query_counts(tokens)
        v = sp.csr_matrix(
            ((1.0 + np.log(cnt)) * self.idf[idx], (np.zeros(idx.size, dtype=np.int64), idx)),
            shape=(1, self.X.shape[1]),
        )
        return normalize(v, norm="l2", copy=False) if idx.size else v

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        q = self.qvec(tokens)
        if q.nnz == 0:
            return np.zeros(self.X.shape[0])
        return np.asarray((self.X @ q.T).todense()).ravel()


class LSA:
    """Latent semantic analysis: SVD of the TF-IDF matrix, cosine in the latent space."""

    def __init__(self, vsm: TfidfVSM, dims: int = 100, seed: int = 0):
        from sklearn.decomposition import TruncatedSVD

        n, v = vsm.X.shape
        comps = min(dims, v - 1, n - 1)
        if comps < 2:
            raise ValueError("corpus too small for LSA")
        self.vsm = vsm
        self.svd = TruncatedSVD(n_components=comps, random_state=seed)
        self.Z = normalize(self.svd.fit_transform(vsm.X))

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        q = self.vsm.qvec(tokens)
        if q.nnz == 0:
            return np.zeros(self.Z.shape[0])
        z = normalize(self.svd.transform(q))
        return self.Z @ z.ravel()


class DenseUnavailable(RuntimeError):
    pass


def sentence_transformers_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


class SentenceTransformerEncoder:
    """Lazy wrapper around a sentence-transformers model (optional dependency)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name, self.batch_size, self._model = model_name, batch_size, None

    def __call__(self, texts: List[str]) -> np.ndarray:
        if self._model is None:
            if not sentence_transformers_installed():
                raise DenseUnavailable("pip install sentence-transformers to enable dense retrieval")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return np.asarray(
            self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=len(texts) > 500)
        )


class DenseRetriever:
    """Cosine search over sentence embeddings.  ``encode_fn`` maps list[str] -> (n, d) array.

    Document embeddings can be cached to ``cache_path`` (.npy); the cache is keyed by a
    hash of the document texts, so a changed corpus never reuses stale vectors.
    """

    def __init__(self, texts: Sequence[str], encode_fn: Callable[[List[str]], np.ndarray], cache_path: Optional[str] = None):
        self.encode_fn = encode_fn
        key = hashlib.sha1("\x00".join(texts).encode("utf-8")).hexdigest()[:16]
        emb = None
        if cache_path:
            keyed = f"{cache_path}.{key}.npy"
            if os.path.exists(keyed):
                emb = np.load(keyed)
        if emb is None:
            emb = np.asarray(encode_fn(list(texts)), dtype=np.float32)
            if cache_path:
                np.save(f"{cache_path}.{key}.npy", emb)
        self.E = normalize(emb)

    def scores(self, query: str) -> np.ndarray:
        q = normalize(np.asarray(self.encode_fn([query]), dtype=np.float32))
        return self.E @ q.ravel()
