"""Embedding model and cross-encoder reranker, with offline fallbacks so tests and demos run without downloads."""
from __future__ import annotations

import logging
import re

import numpy as np

from .config import get_config

log = logging.getLogger(__name__)
_WORD = re.compile(r"[a-z0-9_]{2,}")


def _device() -> str:
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"


class Embedder:
    dim = 384

    def __init__(self, backend: str | None = None, model: str | None = None):
        cfg = get_config()["embeddings"]
        backend, model = backend or cfg["backend"], model or cfg["model"]
        self.st = None
        if backend == "bge":
            try:
                from sentence_transformers import SentenceTransformer
                self.st = SentenceTransformer(model, device=_device())
                self.name = model
            except Exception as e:
                log.warning("bge embedder unavailable (%s); falling back to hashing embeddings", type(e).__name__)
        if self.st is None:
            from sklearn.feature_extraction.text import HashingVectorizer
            self.hv = HashingVectorizer(n_features=self.dim, alternate_sign=False, norm="l2", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
            self.name = "hashing"

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        if self.st is not None:
            return self.st.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        return self.hv.transform(texts).toarray().astype("float32")


class Reranker:
    """Returns relevance in 0..1 for (query, doc) pairs."""

    def __init__(self, embedder: Embedder, backend: str | None = None, model: str | None = None):
        cfg = get_config()["reranker"]
        backend, model = backend or cfg["backend"], model or cfg["model"]
        self.embedder, self.ce = embedder, None
        if backend == "bge":
            try:
                from sentence_transformers import CrossEncoder
                self.ce = CrossEncoder(model, device=_device(), max_length=512)
            except Exception as e:
                log.warning("cross-encoder unavailable (%s); falling back to lexical reranker", type(e).__name__)

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros(0)
        if self.ce is not None:
            s = np.asarray(self.ce.predict([(query, d) for d in docs], show_progress_bar=False), dtype="float64")
            return 1 / (1 + np.exp(-s)) if (s.min() < 0 or s.max() > 1) else s
        q = self.embedder.encode([query])[0]
        d = self.embedder.encode(docs)
        cos = d @ q
        qt = set(_WORD.findall(query.lower()))
        overlap = np.array([len(qt & set(_WORD.findall(x.lower()))) / max(1, len(qt)) for x in docs])
        return np.clip(0.5 * cos + 0.5 * overlap, 0, 1)
